import os
from unittest import TestCase
from unittest.mock import Mock, patch

from src.providers.channel import ChannelRejected
from src.providers.quote_identity import budget_token


class QuoteIdentityTests(TestCase):
    def test_binding_must_be_complete(self):
        execution, dedicated = "e" * 32, "d" * 32
        for source in ("google-flow", "google", "grok"):
            prefix = source.upper().replace("-", "_")
            key, mode = prefix + "_IMAGE_BUDGET_TOKEN", prefix + "_BUDGET_MODE"
            with self.subTest(source=source), patch.dict(os.environ, {}, clear=True):
                self.assertEqual(budget_token(source, execution), execution)
                os.environ[mode] = "shared"
                self.assertEqual(budget_token(source, execution), execution)
                os.environ[mode] = "dedicated"
                with self.assertRaises(ChannelRejected):
                    budget_token(source, execution)
                os.environ[key] = dedicated
                self.assertEqual(budget_token(source, execution), dedicated)
                os.environ[mode] = "shared"
                with self.assertRaises(ChannelRejected):
                    budget_token(source, execution)
                del os.environ[mode]
                with self.assertRaises(ChannelRejected):
                    budget_token(source, execution)
                os.environ[mode] = "dedicated"
                os.environ[key] = execution
                with self.assertRaises(ChannelRejected):
                    budget_token(source, execution)

    def test_no_channel_request_on_partial_binding(self):
        from src.budget import channel_quote
        from src.providers.channel import ImageChannel
        for source in ("google", "grok"):
            client = Mock()
            channel = ImageChannel("http://channel", "e" * 32, client)
            result = dict(items=[dict(source=source, unit="USD")], basis=dict(count=1))
            with patch.dict(os.environ, {source.upper() + "_IMAGE_BUDGET_TOKEN": "d" * 32}, clear=True):
                reply = channel_quote(result, channel, {"organization_id": "org"}, "model", "image.generate", {})
            self.assertEqual(reply, {"error": {"code": "authorization_required"}})
            self.assertFalse(client.mock_calls)
