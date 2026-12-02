from __future__ import annotations

import unittest

from src.providers.apimart import (
    DEFAULT_APIMART_MODEL,
    SUPPORTED_APIMART_MODELS,
    normalize_apimart_params,
)


class ApimartProviderTests(unittest.TestCase):
    def test_defaults_and_niji_normalization(self):
        norm = normalize_apimart_params({"action": "generate", "prompt": "a quiet mountain temple"})
        self.assertEqual(norm["model"], DEFAULT_APIMART_MODEL)
        self.assertEqual(norm["speed"], "fast")

        niji = normalize_apimart_params({
            "action": "edit",
            "model": "midjourney-niji-8",
            "prompt": "anime hero",
            "aspect_ratio": "16:9",
            "speed": "RELAX",
        })
        self.assertEqual(niji["model"], "midjourney-niji-8")
        self.assertEqual(niji["speed"], "relax")
        self.assertIn(niji["model"], SUPPORTED_APIMART_MODELS)

    def test_rejects_inpaint_and_unknown_model(self):
        with self.assertRaises(ValueError) as ctx:
            normalize_apimart_params({"action": "inpaint", "prompt": "mask edit"})
        self.assertEqual(str(ctx.exception), "unsupported_parameter")

        with self.assertRaises(ValueError) as ctx2:
            normalize_apimart_params({"action": "generate", "model": "mj-v9", "prompt": "test"})
        self.assertEqual(str(ctx2.exception), "capability_not_supported")

    def test_queue_prepare_and_semaphore_accept_apimart(self):
        from src.queue import TaskQueueManager

        class _DummyChannel:
            def capabilities(self):
                return {"channel_id": "apimart", "models": []}

        q = TaskQueueManager(
            tasks=None,
            artifacts=None,
            codex_provider=None,
            gemini_provider=None,
            apimart_channel=_DummyChannel(),
            google_authorize=lambda pid, _: {"organization_id": "org-1", "project_id": pid},
        )
        prepared = q.prepare(
            "apimart",
            "01a11a52-f152-77fa-ab74-ef21cfefbece",
            {
                "action": "generate",
                "prompt": "heroic sword",
                "model": "midjourney-v8.2",
                "budget_limit": "1.00",
                "stylize": 250,
                "chaos": 10,
                "sref": "https://cdn.example.com/style.png",
                "cref": "https://cdn.example.com/char.png",
                "cw": 90,
                "upscale": "2k",
                "upscale_index": 1,
            },
        )
        self.assertEqual(prepared["channel_runtime"], "apimart-channel-v1")
        self.assertEqual(prepared["model"], "midjourney-v8.2")
        self.assertEqual(prepared["stylize"], 250)
        self.assertTrue(prepared["upscale"])
        self.assertIs(q._get_semaphore("apimart"), q.apimart_sem)


if __name__ == "__main__":
    unittest.main()
