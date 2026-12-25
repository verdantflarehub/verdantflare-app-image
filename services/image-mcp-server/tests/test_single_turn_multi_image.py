"""Comprehensive backend tests for ChatGPT single-turn multi-image T3 slice."""
from __future__ import annotations

import asyncio
import hashlib
import io
import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

from PIL import Image
from starlette.testclient import TestClient

import src.server as server_mod
from src.artifacts import ArtifactStore
from src.channel_authority import CALLER
from src.content_rating import ContentRatingStore
from src.execution_proof import proof
from src.outputs import OutputResolutionError
from src.providers.channel import ChannelEmptyResult
from src.queue import TaskJob, TaskQueueManager
from src.tasks import TaskNotFound, TaskStore


def _make_png(color: tuple[int, int, int], size: tuple[int, int] = (64, 48)) -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", size, color=color).save(buf, format="PNG")
    return buf.getvalue()


class _FakeMultiChannel:
    """Fake multi-image channel implementing submit/recover/results."""

    supports_multi_results = True

    def __init__(self, images: list[tuple[bytes, str]], *, call_id: str = "call-multi-1", upstream_count: int = 1):
        self.images = images
        self.call_id = call_id
        self.upstream_count = upstream_count
        self.submit_calls = 0
        self.recover_calls = 0
        self.results_calls = 0
        self.recover_state = "completed"
        self.recover_accepted: bool | None = True

    def submit(self, organization, task_id, operation_id, model_id, payload, account_id=None, budget_limit=None):
        self.submit_calls += 1
        return {
            "accepted": True,
            "state": "completed",
            "call_id": self.call_id,
            "provider_response_id": "resp-multi-001",
            "upstream_request_count": self.upstream_count,
        }

    def recover(self, organization, task_id, operation_id):
        self.recover_calls += 1
        return {
            "accepted": self.recover_accepted,
            "state": self.recover_state,
            "call_id": self.call_id,
            "provider_response_id": "resp-multi-001",
            "upstream_request_count": self.upstream_count,
        }

    def results(self, organization, task_id, call_id):
        self.results_calls += 1
        if not self.images:
            raise ChannelEmptyResult("missing_final_image")
        return list(self.images), {
            "provider_response_id": "resp-multi-001",
            "upstream_request_count": self.upstream_count,
        }


class SingleTurnMultiImageBackendTests(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        root = Path(self._tmp.name)

        self.tasks = TaskStore(root / "tasks.db")
        self.artifacts = ArtifactStore(root / "artifacts")
        self.addCleanup(self.artifacts._thumb_executor.shutdown, wait=True)
        self.ratings = ContentRatingStore(self.tasks.db_path, domain="image")
        self.tasks.ensure_ready()
        self.artifacts.ensure_ready()
        self.ratings.ensure_ready()

        self.img_red = _make_png((200, 30, 30), (64, 48))
        self.img_green = _make_png((30, 200, 30), (80, 60))
        self.img_blue = _make_png((30, 30, 200), (96, 72))
        self.img_yellow = _make_png((200, 200, 30), (48, 48))

        self.channel = _FakeMultiChannel(
            [(self.img_red, "image/png"), (self.img_green, "image/png"), (self.img_blue, "image/png")]
        )
        self.authorize_mock = Mock(return_value={"organization_id": "org-a", "user_id": "user-a"})
        self.queue = TaskQueueManager(
            self.tasks,
            self.artifacts,
            Mock(),
            Mock(),
            google_authorize=self.authorize_mock,
            chatgpt_channel=self.channel,
        )

        from tests.local_archive import install_station
        install_station(self, self.authorize_mock.return_value)
        self._patches = [
            patch.object(server_mod, "authorize", self.authorize_mock),
            patch.dict(os.environ, {"IMAGE_MCP_BEARER_TOKEN": "multi-secret-token"}, clear=False),
            patch.object(server_mod, "tasks", self.tasks),
            patch.object(server_mod, "artifacts", self.artifacts),
            patch.object(server_mod, "ratings", self.ratings),
            patch.object(server_mod, "queue_manager", self.queue),
        ]
        for p in self._patches:
            p.start()
            self.addCleanup(p.stop)

        server_mod.app.state.tasks = self.tasks
        server_mod.app.state.artifacts = self.artifacts
        server_mod.app.state.ratings = self.ratings
        server_mod.app.state.queue_manager = self.queue
        server_mod.app.state.authority_client = Mock()
        self.client = TestClient(server_mod.app)
        self.addCleanup(self.client.close)
        self.auth_headers = {"Authorization": "Bearer multi-secret-token"}

    def _run_multi_job(self, idem: str = "idem-1", project_id: str = "proj-a", images=None):
        if images is not None:
            self.channel.images = images
        params = self.queue.prepare(
            "codex",
            project_id,
            {
                "action": "generate",
                "prompt": "灰跑鞋三个视角，每个视角单独出图",
                "budget_limit": "1",
                "allow_multi_image": True,
            },
        )
        rec = self.tasks.create(project_id, idem, "codex", params, model=params.get("model") or "gpt-image-2.6-sunburst")
        self.tasks.claim_task(rec.task_id)
        job = TaskJob(rec.task_id, project_id, "codex", "generate", params)
        self.queue._execute_channel(job)
        return self.tasks.get(rec.task_id)

    def test_unified_outputs_projection_across_mcp_dashboard_and_proof(self) -> None:
        task = self._run_multi_job(idem="idem-three")
        self.assertEqual(task.status, "completed")
        self.assertEqual(self.channel.submit_calls, 1)

        # 1. image.result returns unified ordered outputs + received_count + top-level primary compat
        res_data = json.loads(server_mod.image_result(task.task_id).content[0].text)
        self.assertEqual(res_data["received_count"], 3)
        native = [row["artifact_id"] for row in self.tasks.list_task_outputs(task.task_id)]
        fixed = ["vfa1_" + self.tasks.station_output(task, self.authorize_mock.return_value, idx)
                 ["content_ref"]["version_id"] for idx in range(3)]
        self.assertEqual(res_data["artifact_id"], fixed[0])
        self.assertEqual(len(set(fixed)), 3)
        outputs = res_data["outputs"]
        self.assertEqual([o["index"] for o in outputs], [0, 1, 2])
        self.assertEqual([item["artifact_id"] for item in outputs], fixed)
        self.assertEqual(
            [(o["width"], o["height"], o["media_type"]) for o in outputs],
            [(64, 48, "image/png"), (80, 60, "image/png"), (96, 72, "image/png")],
        )
        self.assertEqual(
            [o["sha256"] for o in outputs],
            [
                hashlib.sha256(self.img_red).hexdigest(),
                hashlib.sha256(self.img_green).hexdigest(),
                hashlib.sha256(self.img_blue).hexdigest(),
            ],
        )

        # 2. image.status returns received_count without loading full outputs
        status_data = json.loads(server_mod.image_status(task.task_id).content[0].text)
        self.assertEqual(status_data["received_count"], 3)
        self.assertNotIn("outputs", status_data)

        # 3. image.wait returns completed result with unified outputs
        wait_res = asyncio.run(server_mod._wait_for_task(task.task_id, timeout_seconds=1.0))
        self.assertFalse(wait_res["timed_out"])
        self.assertEqual(wait_res["result"]["received_count"], 3)
        self.assertEqual([o["artifact_id"] for o in wait_res["result"]["outputs"]], [o["artifact_id"] for o in outputs])

        # 4. Dashboard detail & list
        detail_resp = self.client.get(f"/api/tasks/{task.task_id}", headers=self.auth_headers)
        self.assertEqual(detail_resp.status_code, 200)
        detail = detail_resp.json()
        self.assertEqual(detail["received_count"], 3)
        self.assertEqual([o["artifact_id"] for o in detail["outputs"]], native)

        list_resp = self.client.get("/api/tasks?project_id=proj-a", headers=self.auth_headers)
        self.assertEqual(list_resp.status_code, 200)
        list_item = list_resp.json()["tasks"][0]
        self.assertEqual(list_item["received_count"], 3)
        self.assertNotIn("outputs", list_item)

        # 5. execution_proof enumerates all 3 outputs and upstream send evidence
        p = proof(task, self.artifacts, tasks_store=self.tasks)
        self.assertEqual(p["received_count"], 3)
        self.assertEqual([o["index"] for o in p["outputs"]], [0, 1, 2])
        self.assertEqual([o["artifact_id"] for o in p["outputs"]], native)
        self.assertEqual(p["channel_call_id"], "call-multi-1")
        self.assertEqual(p["upstream_request_count"], 1)

    def test_boundaries_two_of_three_four_outputs_zero_outputs_and_running_no_count(self) -> None:
        # Running task does not expose final received_count
        params = self.queue.prepare("codex", "proj-a", {"action": "generate", "prompt": "running", "budget_limit": "1"})
        running = self.tasks.create("proj-a", "idem-run", "codex", params)
        self.tasks.claim_task(running.task_id)
        st = json.loads(server_mod.image_status(running.task_id).content[0].text)
        self.assertNotIn("received_count", st)

        # 3 requested, 2 received
        t2 = self._run_multi_job(idem="idem-two", images=[(self.img_red, "image/png"), (self.img_green, "image/png")])
        r2 = json.loads(server_mod.image_result(t2.task_id).content[0].text)
        self.assertEqual(t2.status, "completed")
        self.assertEqual(r2["received_count"], 2)

        # >3 (4 received)
        t4 = self._run_multi_job(
            idem="idem-four",
            images=[
                (self.img_red, "image/png"),
                (self.img_green, "image/png"),
                (self.img_blue, "image/png"),
                (self.img_yellow, "image/png"),
            ],
        )
        r4 = json.loads(server_mod.image_result(t4.task_id).content[0].text)
        self.assertEqual(r4["received_count"], 4)
        self.assertEqual([o["index"] for o in r4["outputs"]], [0, 1, 2, 3])

        # 0 images -> failed via existing failure path
        t0 = self._run_multi_job(idem="idem-zero", images=[])
        self.assertEqual(t0.status, "failed")
        self.assertEqual(t0.error, "missing_final_image")

    def test_legacy_compatibility_single_extra_overlap_and_unresolvable_error(self) -> None:
        # 1. Legacy single-image task
        a_single = self.artifacts.create_from_bytes("proj-a", "single.png", self.img_red, metadata={"width": 64, "height": 48})
        t_single = self.tasks.create("proj-a", "leg-single", "codex", {"prompt": "old single"})
        self.tasks.update_status(t_single.task_id, "completed", artifact_id=a_single.artifact_id)
        r_single = json.loads(server_mod.image_result(t_single.task_id).content[0].text)
        self.assertEqual(r_single["received_count"], 1)
        self.assertEqual(r_single["outputs"][0]["artifact_id"], a_single.artifact_id)

        # 2. Legacy task with overlapping candidates + extra_artifact_ids and primary not first in candidates
        a0 = self.artifacts.create_from_bytes("proj-a", "a0.png", self.img_red)
        a1 = self.artifacts.create_from_bytes("proj-a", "a1.png", self.img_green)
        a2 = self.artifacts.create_from_bytes("proj-a", "a2.png", self.img_blue)
        a3 = self.artifacts.create_from_bytes("proj-a", "a3.png", self.img_yellow)
        t_mix = self.tasks.create(
            "proj-a",
            "leg-mix",
            "midjourney",
            {
                "prompt": "old mix",
                "metadata": {
                    "candidates": [
                        {"candidate_index": 2, "artifact_id": a2.artifact_id},
                        {"candidate_index": 0, "artifact_id": a0.artifact_id},
                        {"candidate_index": 1, "artifact_id": a1.artifact_id},
                    ],
                    "extra_artifact_ids": [a1.artifact_id, a3.artifact_id, a2.artifact_id],
                },
            },
        )
        self.tasks.update_status(t_mix.task_id, "completed", artifact_id=a0.artifact_id)
        r_mix = json.loads(server_mod.image_result(t_mix.task_id).content[0].text)
        self.assertEqual(r_mix["received_count"], 4)
        self.assertEqual(
            [o["artifact_id"] for o in r_mix["outputs"]],
            [a0.artifact_id, a1.artifact_id, a2.artifact_id, a3.artifact_id],
        )
        # Missing dimensions in legacy candidates are backfilled via project-scoped ArtifactStore probe
        self.assertEqual((r_mix["outputs"][1]["width"], r_mix["outputs"][1]["height"]), (80, 60))

        # 3. Legacy ChatGPT task where extra_artifact_ids lives ONLY on primary artifact metadata
        e1 = self.artifacts.create_from_bytes("proj-a", "e1.png", self.img_green, metadata={"task_id": "pending"})
        p1 = self.artifacts.create_from_bytes("proj-a", "p1.png", self.img_red, metadata={"extra_artifact_ids": [e1.artifact_id]})
        t_chat_leg = self.tasks.create("proj-a", "leg-chat", "codex", {"prompt": "old chatgpt multi"})
        self.tasks.update_status(t_chat_leg.task_id, "completed", artifact_id=p1.artifact_id)
        # Update e1 metadata to reference the task_id like legacy queue.py did
        self.artifacts.create_from_bytes(
            "proj-a", "e1.png", self.img_green, artifact_id=e1.artifact_id, metadata={"task_id": t_chat_leg.task_id}
        )
        r_chat_leg = json.loads(server_mod.image_result(t_chat_leg.task_id).content[0].text)
        self.assertEqual([o["artifact_id"] for o in r_chat_leg["outputs"]], [p1.artifact_id, e1.artifact_id])

        # 4. Unresolvable artifact ID explicitly errors instead of silently dropping or scanning other projects
        other_proj_art = self.artifacts.create_from_bytes("proj-b", "secret.png", self.img_blue)
        t_bad = self.tasks.create(
            "proj-a",
            "leg-bad",
            "codex",
            {"prompt": "broken legacy", "metadata": {"extra_artifact_ids": [other_proj_art.artifact_id]}},
        )
        self.tasks.update_status(t_bad.task_id, "completed", artifact_id=a0.artifact_id)
        with self.assertRaises(OutputResolutionError):
            server_mod.image_result(t_bad.task_id)
        detail_bad = self.client.get(f"/api/tasks/{t_bad.task_id}", headers=self.auth_headers)
        self.assertEqual(detail_bad.status_code, 500)
        self.assertEqual(detail_bad.json()["error_code"], "unresolvable_output_artifact")

    def test_partial_persistence_idempotent_recovery_permanent_failure_freeze_and_delete_race(self) -> None:
        # 1. Fail on writing the 3rd artifact (index 2), then recover idempotently without re-submitting
        params = self.queue.prepare(
            "codex", "proj-a", {"action": "generate", "prompt": "partial", "budget_limit": "1", "allow_multi_image": True}
        )
        rec = self.tasks.create("proj-a", "idem-partial", "codex", params)
        self.tasks.claim_task(rec.task_id)
        job = TaskJob(rec.task_id, "proj-a", "codex", "generate", params)

        real_create = self.artifacts.create_from_bytes
        write_calls = []

        def flaky_create(*args, **kwargs):
            write_calls.append(kwargs.get("artifact_id"))
            if len(write_calls) == 3:
                raise OSError("simulated disk write failure on image 3")
            return real_create(*args, **kwargs)

        with patch.object(self.artifacts, "create_from_bytes", side_effect=flaky_create):
            self.queue._execute_channel(job)

        mid = self.tasks.get(rec.task_id)
        self.assertEqual(mid.status, "failed")
        self.assertEqual(mid.phase, "collection_failed")
        self.assertEqual(mid.error, "partial_persistence")
        self.assertEqual(len(self.tasks.list_task_outputs(rec.task_id)), 2)
        self.assertEqual(self.channel.submit_calls, 1)

        # Recover: must NOT call submit again, must reuse first 2 committed outputs, only write 3rd!
        recovery_writes = []

        def track_create(*args, **kwargs):
            recovery_writes.append(kwargs.get("artifact_id"))
            return real_create(*args, **kwargs)

        with patch.object(self.artifacts, "create_from_bytes", side_effect=track_create):
            self.queue._recover_channel_task(mid)
            self.assertEqual(recovery_writes, [])
            self.queue.recover_original(mid.task_id, self.authorize_mock.return_value, "c"*32)

        done = self.tasks.get(rec.task_id)
        self.assertEqual(done.status, "completed")
        self.assertEqual(self.channel.submit_calls, 1)  # Zero extra upstream submits!
        self.assertEqual(self.channel.recover_calls, 0)
        self.assertEqual(len(recovery_writes), 1)  # First 2 outputs reused idempotently!
        self.assertEqual(len(self.tasks.list_task_outputs(rec.task_id)), 3)

        # 2. Terminal freeze: late recovery on completed task logs diagnostic without altering result
        orig_art = done.artifact_id
        self.queue._recover_channel_task(done)
        frozen = self.tasks.get(rec.task_id)
        self.assertEqual(frozen.status, "completed")
        self.assertEqual(frozen.artifact_id, orig_art)
        self.assertTrue(frozen.request_params.get("late_diagnostics"))

        # 3. Permanent failure after partial persistence keeps committed outputs readable with error.code=partial_persistence
        params2 = self.queue.prepare(
            "codex", "proj-a", {"action": "generate", "prompt": "perm-partial", "budget_limit": "1", "allow_multi_image": True}
        )
        rec2 = self.tasks.create("proj-a", "idem-perm-partial", "codex", params2)
        self.tasks.claim_task(rec2.task_id)
        job2 = TaskJob(rec2.task_id, "proj-a", "codex", "generate", params2)
        write_calls.clear()
        with patch.object(self.artifacts, "create_from_bytes", side_effect=flaky_create):
            self.queue._execute_channel(job2)
        self.channel.recover_state = "failed"
        self.channel.recover_accepted = False
        self.queue._recover_channel_task(self.tasks.get(rec2.task_id))
        failed_rec = self.tasks.get(rec2.task_id)
        self.assertEqual(failed_rec.status, "failed")
        self.assertEqual(failed_rec.error, "partial_persistence")
        res_partial = json.loads(server_mod.image_result(rec2.task_id).content[0].text)
        self.assertEqual(res_partial["error"]["code"], "partial_persistence")
        self.assertEqual(res_partial["available_count"], 2)
        self.assertEqual(len(res_partial["outputs"]), 2)
        # Committed artifact remains readable via authorized HTTP content endpoint
        c_resp = self.client.get(
            f"/artifacts/{res_partial['outputs'][1]['artifact_id']}/content", headers=self.auth_headers
        )
        self.assertEqual(c_resp.status_code, 200)

        # 4. Concurrent delete vs recovery: deleted task cannot be republished
        self.channel.recover_state = "completed"
        self.channel.recover_accepted = True
        params3 = self.queue.prepare(
            "codex", "proj-a", {"action": "generate", "prompt": "del-race", "budget_limit": "1", "allow_multi_image": True}
        )
        rec3 = self.tasks.create("proj-a", "idem-del-race", "codex", params3)
        self.tasks.claim_task(rec3.task_id)
        from src.tasks import TaskConflict
        with self.assertRaises(TaskConflict):
            self.tasks.delete_task(rec3.task_id, confirmed_terminal=True)
        # Retain the concurrent-delete assertion for pre-migration rows.
        with self.tasks._get_conn() as conn:
            conn.execute("UPDATE tasks SET order_id=NULL, order_digest=NULL WHERE task_id=?", (rec3.task_id,))
        self.tasks.delete_task(rec3.task_id, confirmed_terminal=True)
        status_out, completed = self.tasks.complete_channel_task(
            task_id=rec3.task_id, primary_artifact_id="art-0000000000000001", extra_artifact_ids=[]
        )
        self.assertEqual(status_out, "deleted")
        self.assertIsNone(completed)
        with self.assertRaises(TaskNotFound):
            self.tasks.get(rec3.task_id)

    def test_per_artifact_project_authorization_and_nsfw_bidirectional_isolation(self) -> None:
        task = self._run_multi_job(idem="idem-sec", project_id="proj-a")
        outputs = json.loads(server_mod.image_result(task.task_id).content[0].text)["outputs"]
        fixed = [o["artifact_id"] for o in outputs]
        a0, a1, a2 = [row["artifact_id"] for row in self.tasks.list_task_outputs(task.task_id)]

        # 1. Unauthenticated requests rejected with 401
        for path in (
            f"/artifacts/{a0}/content",
            f"/artifacts/{a1}/content",
            f"/artifacts/{a1}/thumbnail?edge=320",
            f"/artifacts/{a1}/thumbnail?edge=640",
            f"/api/tasks/{task.task_id}",
        ):
            self.assertEqual(self.client.get(path).status_code, 401)

        # 2. Cross-project / unauthorized caller rejected with 403 for BOTH primary and extra artifacts
        with patch.dict(
            os.environ,
            {
                "IMAGE_PROJECT_SERVICE_URL": "https://project.internal",
                "IMAGE_PROJECT_SERVICE_TOKEN": "proj-svc-secret-token",
            },
        ), patch("src.dashboard.authorize", side_effect=ValueError("project_access_denied")), patch(
            "src.server.authorize", side_effect=ValueError("project_access_denied")
        ):
            cross_headers = {**self.auth_headers, "X-User-Id": "other-user", "X-Organization-Id": "org-b"}
            for path in (
                f"/artifacts/{a0}/content",
                f"/artifacts/{a1}/content",
                f"/artifacts/{a1}/thumbnail?edge=320",
                f"/artifacts/{a1}/thumbnail?edge=640",
                f"/api/tasks/{task.task_id}",
            ):
                resp = self.client.get(path, headers=cross_headers)
                self.assertEqual(resp.status_code, 403, f"expected 403 for {path}")
            # Even with X-VF-Include-NSFW: 1, project permission is never bypassed
            self.assertEqual(
                self.client.get(f"/artifacts/{a1}/content", headers={**cross_headers, "X-VF-Include-NSFW": "1"}).status_code,
                403,
            )
            tok = CALLER.set({"user_id": "other-user", "organization_id": "org-b"})
            try:
                with self.assertRaisesRegex(ValueError, "project_access_denied"):
                    server_mod.image_result(task.task_id)
            finally:
                CALLER.reset(tok)

        # 3. Per-artifact NSFW isolation direction A: mark ONLY extra artifact a1 as nsfw
        rate_resp = self.client.post(
            f"/api/tasks/{task.task_id}/content-rating",
            json={"artifact_id": a1, "action": "mark", "reason": "extra_nsfw"},
            headers={**self.auth_headers, "X-User-Id": "user-a"},
        )
        self.assertEqual(rate_resp.status_code, 200)
        self.assertEqual(rate_resp.json()["artifact_id"], a1)
        self.assertEqual(rate_resp.json()["rating"], "nsfw")

        # Without X-VF-Include-NSFW: ONLY a1 is blocked; a0 and a2 remain 200; task remains visible with 2 outputs
        self.assertEqual(self.client.get(f"/artifacts/{a1}/content", headers=self.auth_headers).status_code, 404)
        self.assertEqual(self.client.get(f"/artifacts/{a1}/thumbnail?edge=320", headers=self.auth_headers).status_code, 404)
        self.assertEqual(self.client.get(f"/artifacts/{a0}/content", headers=self.auth_headers).status_code, 200)
        self.assertEqual(self.client.get(f"/artifacts/{a2}/content", headers=self.auth_headers).status_code, 200)
        self.assertEqual(self.client.get(f"/artifacts/{a2}/thumbnail?edge=640", headers=self.auth_headers).status_code, 200)

        detail_default = self.client.get(f"/api/tasks/{task.task_id}", headers=self.auth_headers).json()
        self.assertEqual(detail_default["received_count"], 2)
        self.assertEqual([(o["index"], o["artifact_id"]) for o in detail_default["outputs"]], [(0, a0), (2, a2)])

        res_mcp = json.loads(server_mod.image_result(task.task_id).content[0].text)
        self.assertEqual(res_mcp["received_count"], 2)
        self.assertEqual([o["artifact_id"] for o in res_mcp["outputs"]], [fixed[0], fixed[2]])

        # With X-VF-Include-NSFW: 1, all 3 outputs visible
        inc_headers = {**self.auth_headers, "X-VF-Include-NSFW": "1"}
        self.assertEqual(self.client.get(f"/artifacts/{a1}/content", headers=inc_headers).status_code, 200)
        detail_inc = self.client.get(f"/api/tasks/{task.task_id}", headers=inc_headers).json()
        self.assertEqual(detail_inc["received_count"], 3)

        # Clear a1, then test direction B: mark ONLY primary a0 as nsfw (via MCP image.rate_content)
        self.client.post(
            f"/api/tasks/{task.task_id}/content-rating",
            json={"artifact_id": a1, "action": "clear", "reason": "clear_a1"},
            headers={**self.auth_headers, "X-User-Id": "user-a"},
        )
        server_mod.image_rate_content(version_id=a0, rating="nsfw", reason="primary_only_nsfw")
        # Primary rating MUST NOT copy to extra artifacts a1 / a2
        self.assertEqual(self.client.get(f"/artifacts/{a0}/content", headers=self.auth_headers).status_code, 404)
        self.assertEqual(self.client.get(f"/artifacts/{a1}/content", headers=self.auth_headers).status_code, 200)
        self.assertEqual(self.client.get(f"/artifacts/{a2}/content", headers=self.auth_headers).status_code, 200)
        detail_b = self.client.get(f"/api/tasks/{task.task_id}", headers=self.auth_headers).json()
        self.assertEqual(detail_b["received_count"], 2)
        self.assertEqual([(o["index"], o["artifact_id"]) for o in detail_b["outputs"]], [(1, a1), (2, a2)])
        self.assertNotEqual(detail_b["artifact_id"], a0)

        # Orders retain outputs and ratings. Legacy deletion still cleans up all ratings.
        server_mod.image_rate_content(version_id=a2, rating="nsfw", reason="mark_a2_before_delete")
        del_resp = self.client.post(f"/api/tasks/{task.task_id}/delete", headers=self.auth_headers)
        self.assertEqual(del_resp.status_code, 409)
        self.assertEqual(del_resp.json()["code"], "GENERATION_ORDER_RETAINED")
        self.assertEqual(len(self.tasks.list_task_outputs(task.task_id)), 3)
        self.assertEqual(self.client.get(f"/artifacts/{a2}/content", headers=self.auth_headers).status_code, 404)
        with self.tasks._get_conn() as conn:
            conn.execute("UPDATE tasks SET order_id=NULL, order_digest=NULL WHERE task_id=?", (task.task_id,))
        del_resp = self.client.post(f"/api/tasks/{task.task_id}/delete", headers=self.auth_headers)
        self.assertEqual(del_resp.status_code, 200)
        for vid in (task.task_id, a0, a1, a2):
            self.assertEqual(self.ratings.get(vid, allow_task_fallback=False)["rating"], "unrated")

    def test_dashboard_create_task_accepts_boolean_allow_multi_image_only(self) -> None:
        bad = self.client.post(
            "/api/tasks",
            json={"project_id": "proj-a", "engine": "codex", "prompt": "shoes", "allow_multi_image": "yes"},
            headers=self.auth_headers,
        )
        self.assertEqual(bad.status_code, 400)
        self.assertEqual(bad.json()["error"], "invalid_allow_multi_image")

        with patch.object(self.queue, "enqueue", return_value=None):
            ok = self.client.post(
                "/api/tasks",
                json={"project_id": "proj-a", "engine": "codex", "prompt": "shoes", "allow_multi_image": True},
                headers=self.auth_headers,
            )
        self.assertEqual(ok.status_code, 201)
        self.assertTrue(ok.json()["request_params"].get("allow_multi_image"))


if __name__ == "__main__":
    unittest.main()
