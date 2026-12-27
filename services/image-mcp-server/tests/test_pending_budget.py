from unittest import TestCase
from unittest.mock import Mock

from src.providers import google_flow, midjourney
from src.providers.channel import ImageChannel
from src.queue import TaskJob, TaskQueueManager


class PendingBudgetTests(TestCase):
    def setUp(self):
        self.client = Mock()
        self.tasks = Mock(db_path='tasks.db')
        args = ("https://channel.local", "x" * 32, self.client)
        self.queue = TaskQueueManager(
            self.tasks, Mock(), Mock(), Mock(), ImageChannel(*args),
            lambda project, actor: actor,
            scheduler=Mock(), flow_channel=google_flow.FlowChannel(*args),
            midjourney_channel=midjourney.MidjourneyChannel(*args),
        )
        self.addCleanup(self.queue._exec_pool.shutdown)

    def jobs(self):
        for engine, runtime in (("gemini", "google-channel-v1"), ("google-flow", google_flow.RUNTIME),
                                ("midjourney", midjourney.RUNTIME)):
            params = {"action": "generate", "prompt": "test", "channel_runtime": runtime,
                      "channel_authority": {"organization_id": "org", "user_id": "user"}}
            self.tasks.get.return_value = Mock(status="running", phase=None, order_id=None,
                                               request_params=dict(params))
            yield TaskJob("original", "project", engine, "generate", params)

    def test_pending_rejects_retired_fields_in_either_copy(self):
        for job in self.jobs():
            for field in ("budget_limit", "budget_unit", "price_ceiling", "budget_per_call",
                          "total_budget", "points", "platform_points", "budget", "quote_id",
                          "approval", "approved", "approval_id", "budget_approved"):
                for source, params in (("job", job.params), ("stored", self.tasks.get.return_value.request_params)):
                    with self.subTest(engine=job.engine, field=field, source=source):
                        params[field] = None
                        try:
                            with self.assertRaisesRegex(ValueError, "unsupported_parameter"):
                                self.queue._execute_channel(job)
                        finally:
                            del params[field]
        self.tasks.channel_intent.assert_not_called()
        self.assertEqual(self.client.mock_calls, [])

    def test_original_lookup_is_still_allowed(self):
        class LookupReached(Exception):
            pass

        self.client.get.side_effect = self.client.stream.side_effect = LookupReached
        for job in self.jobs():
            for recovery in (True, False):
                with self.subTest(engine=job.engine, recovery=recovery):
                    self.client.reset_mock()
                    job.params["budget_limit"] = "1"
                    record = self.tasks.get.return_value
                    record.request_params["budget_limit"] = "1"
                    record.phase = None if recovery else "channel_running"
                    with self.assertRaises(LookupReached):
                        self.queue._execute_channel(job, recovery=recovery)
                    self.assertEqual(len(self.client.mock_calls), 1)
                    call = self.client.mock_calls[0]
                    if call[0] == "stream":
                        self.assertEqual(call.args[0], "GET")
                        self.assertIsNone(call.kwargs.get("json"))
                    else:
                        self.assertEqual(call[0], "get")
                    self.assertTrue(call.args[-1].endswith("/by-idempotency/original"))
        self.tasks.channel_intent.assert_not_called()
