from __future__ import annotations

import unittest

from src.providers.apimart import (
    DEFAULT_APIMART_MODEL,
    SUPPORTED_APIMART_MODELS,
    normalize_apimart_params,
)


class ApimartProviderTests(unittest.TestCase):
    def test_image_weight_bounds(self):
        for model, maximum in (("midjourney-niji-8", 2), ("midjourney-v8.2", 3), ("midjourney-v9", 3)):
            params = {"model": model, "prompt": "temple"}
            self.assertNotIn("iw", normalize_apimart_params(params))
            for value in (0, 1.25, maximum):
                self.assertEqual(normalize_apimart_params({**params, "iw": value})["iw"], value)
            for value in (-1, True, "1", maximum + 0.01, float("nan")):
                with self.assertRaisesRegex(ValueError, "unsupported_parameter"):
                    normalize_apimart_params({**params, "iw": value})

    def test_defaults_and_niji_normalization(self):
        norm = normalize_apimart_params({"action": "generate", "prompt": "a quiet mountain temple"})
        self.assertEqual(norm["model"], "midjourney-v8.2")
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

    def test_v8_2_edit_mode_params_and_guardrails(self):
        norm = normalize_apimart_params({
            "action": "edit",
            "model": "midjourney-v8.2",
            "prompt": "keep face from first image and place in second scene",
            "aspect_ratio": "16:9",
            "hd": True,
            "raw": True,
            "negative_prompt": "blurry, watermark",
            "sref": "1234567890 random",
            "sw": 250,
            "weird": 100,
            "personalize": "mood_code_1",
        })
        self.assertTrue(norm["hd"])
        self.assertTrue(norm["raw"])
        self.assertEqual(norm["sref"], "1234567890 random")
        self.assertEqual(norm["sw"], 250)
        self.assertEqual(norm["weird"], 100)
        self.assertEqual(norm["personalize"], "mood_code_1")

        with self.assertRaises(ValueError) as ctx_draft:
            normalize_apimart_params({
                "action": "edit",
                "model": "midjourney-v8.2",
                "prompt": "change sky --draft",
            })
        self.assertEqual(str(ctx_draft.exception), "unsupported_parameter")

        with self.assertRaises(ValueError) as ctx_raw:
            normalize_apimart_params({
                "action": "edit",
                "model": "midjourney-v8.2",
                "prompt": "cinematic light --style raw",
            })
        self.assertEqual(str(ctx_raw.exception), "unsupported_parameter")

        with self.assertRaises(ValueError) as ctx_niji:
            normalize_apimart_params({
                "action": "edit",
                "model": "midjourney-niji-8",
                "prompt": "anime portrait",
                "cref": "https://cdn.example.com/char.png",
            })
        self.assertEqual(str(ctx_niji.exception), "unsupported_parameter")

    def test_v9_thinking_and_guardrails(self):
        norm_v9 = normalize_apimart_params({
            "action": "generate",
            "model": "midjourney-v9",
            "prompt": "integrate hero into wet neon alley",
            "aspect_ratio": "16:9",
            "raw": True,
            "hd": True,
            "thinking": True,
        })
        self.assertEqual(norm_v9["model"], "midjourney-v9")
        self.assertTrue(norm_v9["thinking"])

        # Omitted model on edit defaults to midjourney-v8.2; explicit midjourney-v9 on edit is rejected
        norm_default_edit = normalize_apimart_params({
            "action": "edit",
            "prompt": "change jacket to crimson",
        })
        self.assertEqual(norm_default_edit["model"], "midjourney-v8.2")

        with self.assertRaises(ValueError) as ctx_v9_edit:
            normalize_apimart_params({
                "action": "edit",
                "model": "midjourney-v9",
                "prompt": "edit with v9",
            })
        self.assertEqual(str(ctx_v9_edit.exception), "capability_not_supported")

        with self.assertRaises(ValueError) as ctx_v9_raw:
            normalize_apimart_params({
                "action": "generate",
                "model": "midjourney-v9",
                "prompt": "portrait --style raw",
            })
        self.assertEqual(str(ctx_v9_raw.exception), "unsupported_parameter")

        for legacy in ("midjourney-v8.2", "midjourney-niji-8"):
            with self.assertRaises(ValueError) as ctx_think:
                normalize_apimart_params({
                    "action": "generate",
                    "model": legacy,
                    "prompt": "scene",
                    "thinking": True,
                })
            self.assertEqual(str(ctx_think.exception), "unsupported_parameter")

    def test_image_channel_results_decodes_four_images_top_level_and_legacy_nested(self):
        import base64
        import io
        import httpx
        from PIL import Image
        from src.providers.channel import ImageChannel

        def _make_png(color):
            buf = io.BytesIO()
            Image.new("RGB", (8, 8), color=color).save(buf, format="PNG")
            return buf.getvalue()

        raws = [_make_png((10 * i, 20 * i, 30 * i)) for i in range(1, 5)]
        entries = [{"mime_type": "image/png", "data": base64.b64encode(raw).decode("ascii")} for raw in raws]

        for mode in ("top_level", "legacy_nested"):
            def handler(request: httpx.Request, _mode=mode) -> httpx.Response:
                base_payload = {
                    "schema_version": 1,
                    "task_id": "task-mj-4",
                    "call_id": "call-mj-4",
                    "state": "completed",
                    "accepted": True,
                }
                if _mode == "top_level":
                    base_payload["image"] = entries[0]
                    base_payload["images"] = entries
                else:
                    base_payload["image"] = {**entries[0], "images": entries}
                return httpx.Response(200, json=base_payload)

            with httpx.Client(transport=httpx.MockTransport(handler)) as client:
                ch = ImageChannel("http://apimart.local", "t" * 40, client)
                decoded, _ = ch.results("org-1", "task-mj-4", "call-mj-4")
                self.assertEqual(len(decoded), 4)
                self.assertEqual([data for data, _ in decoded], raws)
                self.assertTrue(all(mime == "image/png" for _, mime in decoded))


if __name__ == "__main__":
    unittest.main()
