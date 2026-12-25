from __future__ import annotations

import asyncio
import base64
import io
import sqlite3
import tempfile
import threading
import time
import unittest
from pathlib import Path
from unittest import mock

from PIL import Image

from src import tasks as tasks_mod
from src.artifacts import ArtifactStore
from src.queue import TaskQueueManager, _DynamicConcurrencyGate
from src.tasks import TaskStore


def _png_b64() -> str:
    buf = io.BytesIO()
    Image.new("RGB", (16, 16), (10, 180, 120)).save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode()


class _DelayedChannel:
    def __init__(self, endpoint: str, delay_seconds: float, *, on_start=None) -> None:
        self.endpoint = endpoint
        self.delay_seconds = delay_seconds
        self.on_start = on_start
        self._png_bytes = base64.b64decode(_png_b64())
        self.recover_calls: list[str] = []
        self.recover_complete: set[str] = set()

    def submit(self, organization, task_id, operation_id, model_id, payload, account_id=None):
        if self.on_start is not None:
            self.on_start(task_id)
        time.sleep(self.delay_seconds)
        return {
            "schema_version": 1,
            "task_id": task_id,
            "call_id": f"call-{task_id}",
            "accepted": True,
            "state": "completed",
        }

    def recover(self, organization, task_id, operation_id):
        self.recover_calls.append(task_id)
        if task_id in self.recover_complete:
            return {
                "schema_version": 1,
                "task_id": task_id,
                "call_id": f"call-{task_id}",
                "accepted": True,
                "state": "completed",
            }
        return {
            "schema_version": 1,
            "task_id": task_id,
            "call_id": f"call-{task_id}",
            "accepted": True,
            "state": "running",
        }

    def result(self, organization, task_id, call_id):
        return self._png_bytes, "image/png"


class TestT31ImagePerfHardening(unittest.TestCase):
    def setUp(self) -> None:
        from tests.local_archive import install_station
        install_station(self, {"organization_id": "org-1", "user_id": "user-1"})
        self._tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name)
        tasks_mod.reset_ready_cache()

    def tearDown(self) -> None:
        tasks_mod.reset_ready_cache()
        self._tmp.cleanup()

    def test_ensure_ready_runs_once_retries_on_failure_and_single_conn_update(self) -> None:
        db1 = self.root / "db1" / "tasks.db"
        db2 = self.root / "db2" / "tasks.db"
        store1 = TaskStore(db1)
        store2 = TaskStore(db2)

        # 1. 首次初始化注入失败，不应写入 ready 缓存，重试应成功
        orig_connect = sqlite3.connect
        calls = {"fail_once": True}

        def _flaky_connect(*args, **kwargs):
            if calls["fail_once"]:
                calls["fail_once"] = False
                raise sqlite3.OperationalError("simulated init failure")
            return orig_connect(*args, **kwargs)

        with mock.patch("src.tasks.sqlite3.connect", side_effect=_flaky_connect):
            with self.assertRaises(sqlite3.OperationalError):
                store1.ensure_ready()

        before = tasks_mod._DDL_INIT_COUNT
        store1.ensure_ready()
        self.assertEqual(tasks_mod._DDL_INIT_COUNT, before + 1)

        # 2. 200 次热路径读写零重复 DDL
        rec = store1.create(project_id="proj-1", idempotency_key="idem-1", engine="codex", model="gpt-image-2.6-sunburst", request_params={"action": "generate", "prompt": "a"})
        after_create = tasks_mod._DDL_INIT_COUNT
        for i in range(100):
            store1.get(rec.task_id)
            store1.update_status(rec.task_id, "running", phase=f"p{i}")
        self.assertEqual(tasks_mod._DDL_INIT_COUNT, after_create)

        # 3. 另一数据库独立初始化
        store2.ensure_ready()
        self.assertEqual(tasks_mod._DDL_INIT_COUNT, after_create + 1)

        # 4. 单次 update_status 严格只建连 1 次
        conn_count = 0
        orig_get_conn = store1._get_conn

        def _counting_conn():
            nonlocal conn_count
            conn_count += 1
            return orig_get_conn()

        with mock.patch.object(store1, "_get_conn", side_effect=_counting_conn):
            updated = store1.update_status(rec.task_id, "completed", phase="completed")
        self.assertEqual(updated.status, "completed")
        self.assertEqual(conn_count, 1)

    def test_cross_channel_parallel_and_no_hol_blocking(self) -> None:
        async def _run() -> None:
            tasks_store = TaskStore(self.root / "tasks.db")
            artifacts_store = ArtifactStore(self.root / "artifacts")
            started_at: dict[str, float] = {}

            chatgpt_ch = _DelayedChannel("http://chatgpt.local", 0.50, on_start=lambda tid: started_at.setdefault(tid, time.monotonic()))
            google_ch = _DelayedChannel("http://google.local", 0.40, on_start=lambda tid: started_at.setdefault(tid, time.monotonic()))
            apimart_ch = _DelayedChannel("http://apimart.local", 0.40, on_start=lambda tid: started_at.setdefault(tid, time.monotonic()))

            auth = lambda project_id, saved=None: {"organization_id": "org-1", "user_id": "user-1"}
            mgr = TaskQueueManager(
                tasks=tasks_store,
                artifacts=artifacts_store,
                codex_provider=mock.MagicMock(),
                gemini_provider=mock.MagicMock(),
                google_channel=google_ch,
                chatgpt_channel=chatgpt_ch,
                apimart_channel=apimart_ch,
                google_authorize=auth,
            )
            await mgr.start()
            try:
                # 先塞满 25 个 ChatGPT 排队任务（超过默认 20 worker / 4 并发）
                for i in range(25):
                    params = {
                        "action": "generate",
                        "prompt": f"cg-{i}",
                        "model": "gpt-image-2.6-sunburst",
                        "channel_runtime": "chatgpt-channel-v1",
                        "channel_authority": {"organization_id": "org-1", "user_id": "user-1"},
                    }
                    rec = tasks_store.create(project_id="proj-1", idempotency_key=f"cg-{i}", engine="codex", model="gpt-image-2.6-sunburst", request_params=params)
                    await mgr.enqueue(rec.task_id, "proj-1", "codex", "generate", params)

                await asyncio.sleep(0.05)

                # 再并行提交 Google 与 APIMart 任务，验证既不被 ChatGPT 队头阻塞，也不互相串行
                enq_t0 = time.monotonic()
                g_params = {
                    "action": "generate",
                    "prompt": "g-1",
                    "model": "gemini-nano-banana-2.1",
                    "channel_runtime": "google-channel-v1",
                    "channel_authority": {"organization_id": "org-1", "user_id": "user-1"},
                }
                a_params = {
                    "action": "generate",
                    "prompt": "a-1",
                    "model": "midjourney-v8.2",
                    "channel_runtime": "apimart-channel-v1",
                    "channel_authority": {"organization_id": "org-1", "user_id": "user-1"},
                }
                g_rec = tasks_store.create(project_id="proj-1", idempotency_key="g-1", engine="gemini", model="gemini-nano-banana-2.1", request_params=g_params)
                a_rec = tasks_store.create(project_id="proj-1", idempotency_key="a-1", engine="apimart", model="midjourney-v8.2", request_params=a_params)
                await mgr.enqueue(g_rec.task_id, "proj-1", "gemini", "generate", g_params)
                await mgr.enqueue(a_rec.task_id, "proj-1", "apimart", "generate", a_params)

                deadline = time.monotonic() + 5.0
                while time.monotonic() < deadline:
                    gr = tasks_store.get(g_rec.task_id)
                    ar = tasks_store.get(a_rec.task_id)
                    if gr.status == "completed" and ar.status == "completed":
                        break
                    await asyncio.sleep(0.02)

                wall = time.monotonic() - enq_t0
                self.assertEqual(tasks_store.get(g_rec.task_id).status, "completed")
                self.assertEqual(tasks_store.get(a_rec.task_id).status, "completed")
                self.assertLess(started_at[g_rec.task_id] - enq_t0, 0.5)
                self.assertLess(started_at[a_rec.task_id] - enq_t0, 0.5)
                # 并行总耗时远小于 0.40 + 0.40 串行累加
                self.assertLess(wall, 0.72)
            finally:
                await mgr.stop()
                mgr._exec_pool.shutdown(wait=True)

        asyncio.run(_run())

    def test_async_gate_threadsafe_update_limit(self) -> None:
        async def _run() -> None:
            gate = _DynamicConcurrencyGate(1)
            gate.bind_loop(asyncio.get_running_loop())
            second_entered = asyncio.Event()

            async def _worker1():
                async with gate.hold_async():
                    await asyncio.sleep(0.3)

            async def _worker2():
                async with gate.hold_async():
                    second_entered.set()

            t1 = asyncio.create_task(_worker1())
            await asyncio.sleep(0.03)
            t2 = asyncio.create_task(_worker2())
            await asyncio.sleep(0.03)
            self.assertFalse(second_entered.is_set())

            # 从外部工作线程提升上限，应通过 call_soon_threadsafe 立即唤醒 worker2
            def _bump():
                gate.update_limit(2)

            th = threading.Thread(target=_bump)
            th.start()
            th.join()
            await asyncio.wait_for(second_entered.wait(), timeout=0.2)
            await asyncio.gather(t1, t2)

        asyncio.run(_run())

    def test_low_freq_reconcile_skips_high_freq_and_delivers_without_client(self) -> None:
        async def _run() -> None:
            tasks_store = TaskStore(self.root / "tasks_reconcile.db")
            artifacts_store = ArtifactStore(self.root / "artifacts_reconcile")
            google_ch = _DelayedChannel("http://google.local", 0.01)
            auth = lambda project_id, saved=None: {"organization_id": "org-1", "user_id": "user-1"}
            mgr = TaskQueueManager(
                tasks=tasks_store,
                artifacts=artifacts_store,
                codex_provider=mock.MagicMock(),
                gemini_provider=mock.MagicMock(),
                google_channel=google_ch,
                google_authorize=auth,
            )
            mgr._low_freq_reconcile_seconds = 60.0
            mgr._last_low_freq_reconcile_at = 100.0

            params = {
                "action": "generate",
                "prompt": "zombie-recover",
                "model": "gemini-nano-banana-2.1",
                "channel_runtime": "google-channel-v1",
                "channel_authority": {"organization_id": "org-1", "user_id": "user-1"},
            }
            rec = tasks_store.create(project_id="proj-1", idempotency_key="z-1", engine="gemini", model="gemini-nano-banana-2.1", request_params=params)
            tasks_store.update_status(rec.task_id, "running", phase="submission_unknown")
            google_ch.recover_complete.add(rec.task_id)

            # 距上次低频对账仅 10s：高频扫描应跳过该 needs_attention 任务
            hi, lo = await mgr._collect_channels_once(now_mono=110.0)
            self.assertEqual((hi, lo), (0, 0))
            self.assertEqual(google_ch.recover_calls, [])

            # 满 60s 后无任何客户端查询，后台低频对账自动推进并完成交付
            hi2, lo2 = await mgr._collect_channels_once(now_mono=160.0)
            self.assertEqual((hi2, lo2), (0, 1))
            self.assertEqual(tasks_store.get(rec.task_id).status, "completed")
            self.assertTrue(bool(tasks_store.get(rec.task_id).artifact_id))

        asyncio.run(_run())

    def test_channel_running_reconcile_uses_execution_started_at_without_attribute_error(self) -> None:
        async def _run() -> None:
            tasks_store = TaskStore(self.root / "tasks_channel_running.db")
            artifacts_store = ArtifactStore(self.root / "artifacts_channel_running")
            google_ch = _DelayedChannel("http://google.local", 0.01)
            auth = lambda project_id, saved=None: {"organization_id": "org-1", "user_id": "user-1"}
            mgr = TaskQueueManager(
                tasks=tasks_store,
                artifacts=artifacts_store,
                codex_provider=mock.MagicMock(),
                gemini_provider=mock.MagicMock(),
                google_channel=google_ch,
                google_authorize=auth,
            )
            mgr._stale_reconcile_seconds = 1800.0
            mgr._low_freq_reconcile_seconds = 60.0
            mgr._last_low_freq_reconcile_at = 100.0

            params = {
                "action": "generate",
                "prompt": "channel-running-check",
                "model": "gemini-nano-banana-2.1",
                "channel_runtime": "google-channel-v1",
                "channel_authority": {"organization_id": "org-1", "user_id": "user-1"},
            }
            fresh = tasks_store.create(project_id="proj-1", idempotency_key="cr-fresh", engine="gemini", model="gemini-nano-banana-2.1", request_params=params)
            tasks_store.claim_task(fresh.task_id)
            tasks_store.update_status(fresh.task_id, "running", phase="channel_running")

            stale = tasks_store.create(project_id="proj-1", idempotency_key="cr-stale", engine="gemini", model="gemini-nano-banana-2.1", request_params=params)
            tasks_store.claim_task(stale.task_id)
            tasks_store.update_status(stale.task_id, "running", phase="channel_running")
            with tasks_store._get_conn() as conn:
                conn.execute(
                    "UPDATE tasks SET execution_started_at = ? WHERE task_id = ?",
                    ("2020-01-01T00:00:00+00:00", stale.task_id),
                )
            google_ch.recover_complete.update({fresh.task_id, stale.task_id})

            # 未到低频周期时：fresh 走高频完成，stale 不触发 AttributeError 且被低频门控跳过
            hi, lo = await mgr._collect_channels_once(now_mono=110.0)
            self.assertEqual((hi, lo), (1, 0))
            self.assertEqual(tasks_store.get(fresh.task_id).status, "completed")
            self.assertEqual(tasks_store.get(stale.task_id).status, "running")

            # 到低频周期后：stale 也被推进完成
            hi2, lo2 = await mgr._collect_channels_once(now_mono=170.0)
            self.assertEqual((hi2, lo2), (0, 1))
            self.assertEqual(tasks_store.get(stale.task_id).status, "completed")

        asyncio.run(_run())


if __name__ == "__main__":
    unittest.main()
