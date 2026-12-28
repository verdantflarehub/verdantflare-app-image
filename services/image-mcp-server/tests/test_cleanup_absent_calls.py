"""待核对任务清理：渠道从未落库的调用（call_not_found）应被清理，其余保持保守。"""
import sqlite3
import tempfile
import unittest
from datetime import datetime, timedelta, timezone
from pathlib import Path

import httpx

from src.artifacts import ArtifactStore
from src.providers.channel import ImageChannel
from src.queue import TaskQueueManager
from src.tasks import TaskStore

TOKEN = "t" * 40


def _channel(handler):
    return ImageChannel("http://channel.test", TOKEN, httpx.Client(transport=httpx.MockTransport(handler)))


def _not_found_py(request):
    return httpx.Response(404, json={"error": "call_not_found"})


def _not_found_go(request):
    return httpx.Response(404, json={"schema_version": 1, "error": {"code": "call_not_found"}})


class TestCallAbsentProbe(unittest.TestCase):
    def test_structured_not_found_is_absent(self):
        self.assertTrue(_channel(_not_found_py).call_absent("org-1", "imgtask-1"))
        self.assertTrue(_channel(_not_found_go).call_absent("org-1", "imgtask-1"))

    def test_other_answers_are_not_absent(self):
        for resp in (httpx.Response(404, content=b'{"error":"other","error":"call_not_found"}'),
                     httpx.Response(404, json={"error": "call_not_found", "call_id": "existing"}),
                     httpx.Response(404, json={"error": "call_not_found", "accepted": True}),
                     httpx.Response(404, text="gateway"),
                     httpx.Response(404, json={"error": "account_not_found"}),
                     httpx.Response(503, json={"error": "call_not_found"}),
                     httpx.Response(200, json={"schema_version": 1})):
            self.assertFalse(_channel(lambda request, r=resp: r).call_absent("org-1", "imgtask-1"))


class _Apimart:
    """cleanup-unknown 只认渠道内已存在的 acceptance_unknown 记录。"""

    def __init__(self, probe):
        self.probe = probe
        self.cleaned = []

    def recover(self, org, task_id, op_id):
        raise RuntimeError("channel_response_unavailable")

    def cleanup_unknown(self, org, op_ids):
        self.cleaned.append(list(op_ids))
        return {"schema_version": 1, "cleaned_count": 0, "rejected_operations": []}

    def call_absent(self, org, op_id):
        return self.probe(op_id)


class _Midjourney:
    def __init__(self, probe):
        self.probe = probe

    def execute(self, manager, job, recovery=False):
        raise RuntimeError("404")

    def call_absent(self, org, op_id):
        return self.probe(op_id)


class TestCleanupAbsentCalls(unittest.TestCase):
    def _store(self, tmp):
        root = Path(tmp)
        store = TaskStore(db_path=root / "tasks.db")
        store.ensure_ready()
        return store, ArtifactStore(root_dir=root / "projects")

    def _unknown(self, store, key, engine, runtime, age):
        rec = store.create(project_id="p1", idempotency_key=key, engine=engine, model="midjourney-v8.2",
                           request_params={"prompt": key, "action": "generate", "channel_runtime": runtime,
                                           "channel_authority": {"organization_id": "org-1", "user_id": "u1"}})
        store.update_status(rec.task_id, "running", phase="submission_unknown", error="submission_unknown")
        created = (datetime.now(timezone.utc) - age).isoformat()
        with sqlite3.connect(store.db_path) as conn:
            conn.execute("UPDATE tasks SET created_at=?, order_id=NULL, order_digest=NULL WHERE task_id=?", (created, rec.task_id))
        return rec.task_id

    def test_absent_old_calls_are_cleaned_and_others_retained(self):
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
            store, arts = self._store(tmp)
            old = timedelta(days=2)
            absent_apimart = self._unknown(store, "a1", "apimart", "apimart-channel-v1", old)
            present_apimart = self._unknown(store, "a2", "apimart", "apimart-channel-v1", old)
            fresh_apimart = self._unknown(store, "a3", "apimart", "apimart-channel-v1", timedelta(minutes=2))
            absent_mj = self._unknown(store, "m1", "midjourney", "midjourney-channel-v1", old)

            probes = []

            def probe(op_id):
                probes.append(op_id)
                return op_id != present_apimart

            qm = TaskQueueManager(tasks=store, artifacts=arts, codex_provider=None, gemini_provider=None,
                                  apimart_channel=_Apimart(probe), midjourney_channel=_Midjourney(probe),
                                  google_authorize=lambda proj, auth: auth)
            result = qm.cleanup_tasks(clean_unknown=True, clean_failed=False,
                                      task_ids={absent_apimart, present_apimart, fresh_apimart, absent_mj})

            self.assertEqual(set(result["cleaned_unknown_task_ids"]), {absent_apimart, absent_mj})
            self.assertEqual(set(result["retained_unknown_task_ids"]), {present_apimart, fresh_apimart})
            self.assertEqual(result["retained_unknown_count"], 2)
            self.assertNotIn(fresh_apimart, probes, "提交安全窗口内不得探测判终")
            for tid in (present_apimart, fresh_apimart):
                self.assertEqual(store.get(tid).status, "running")


class TestSubmitStructuredRejection(unittest.TestCase):
    """渠道受理前的结构化拒绝应直接判失败，不能落成永远待核对的僵尸任务。"""

    def _submit(self, resp):
        return _channel(lambda request: resp).submit("org-1", "imgtask-1", "imgtask-1", "m", {})

    def test_pre_admission_refusals_are_rejected(self):
        for resp, code in ((httpx.Response(409, json={"error": "quota_exhausted", "code": "QUOTA_EXHAUSTED"}), "quota_exhausted"),
                           (httpx.Response(400, json={"error": "capability_not_supported"}), "capability_not_supported"),
                           (httpx.Response(503, json={"error": "channel_unavailable", "schema_version": 1,
                                                      "accepted": False, "state": "rejected"}), "channel_unavailable")):
            result = self._submit(resp)
            self.assertIs(result["accepted"], False)
            self.assertEqual(result["state"], "rejected")
            self.assertEqual(result["reason_code"], code)

    def test_ambiguous_failures_stay_unknown(self):
        for resp in (httpx.Response(409, content=b'{"error":"idempotency_conflict","error":"blocked"}'),
                     httpx.Response(422, json={"error": "blocked", "accepted": True}),
                     httpx.Response(409, json={"error": "idempotency_conflict"}),
                     httpx.Response(404, json={"error": "call_not_found"}),
                     httpx.Response(500, text="boom"),
                     httpx.Response(503, json={"error": "channel_unavailable"}),
                     httpx.Response(502, text="bad gateway")):
            result = self._submit(resp)
            self.assertIsNone(result["accepted"])
            self.assertEqual(result["state"], "acceptance_unknown")

    def test_rejection_only_applies_to_submit(self):
        from src.providers.channel import ChannelRejected, ChannelUnavailable
        ch = _channel(lambda request: httpx.Response(409, json={"error": "quota_exhausted"}))
        with self.assertRaises(ChannelUnavailable) as ctx:
            ch.recover("org-1", "imgtask-1", "imgtask-1")
        self.assertNotIsInstance(ctx.exception, ChannelRejected)


if __name__ == "__main__":
    unittest.main()
