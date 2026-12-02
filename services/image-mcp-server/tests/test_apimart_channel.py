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


if __name__ == "__main__":
    unittest.main()
