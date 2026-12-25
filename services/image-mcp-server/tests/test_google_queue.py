import io
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

from PIL import Image

from src.artifacts import ArtifactStore
from src.providers.google_channel import ChannelUnavailable
from src.queue import TaskJob, TaskQueueManager
from src.tasks import TaskStore


class GoogleQueueTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        root = Path(temporary.name)
        self.store = TaskStore(root / 'tasks.db')
        self.channel = Mock()
        self.authorize = Mock(return_value={'organization_id': 'org'})
        self.queue = TaskQueueManager(self.store, ArtifactStore(root / 'artifacts'),
            Mock(), Mock(), self.channel, self.authorize)
        self.params = {'action': 'generate', 'prompt': 'test',
            'channel_runtime': 'google-channel-v1',
            'channel_authority': {'organization_id': 'org', 'user_id': 'user'}}
        self.record = self.store.create('project-test', 'operation', 'gemini', self.params)
        self.job = TaskJob(self.record.task_id, 'project-test', 'gemini', 'generate', self.params)
        self.store.claim_task(self.record.task_id)

    def test_old_limit_never_replays_pending_submission(self):
        self.job.params["budget_limit"] = "1"
        with self.assertRaisesRegex(ValueError, "unsupported_parameter"):
            self.queue._execute_google(self.job)
        self.channel.submit.assert_not_called()

    def test_restart_preserves_unknown_and_only_reads(self):
        self.channel.submit.return_value = {'accepted': None, 'state': 'acceptance_unknown'}
        self.queue._execute_google(self.job)
        self.assertEqual(self.store.recover_hanging_tasks(), 0)
        self.channel.recover.side_effect = ChannelUnavailable('not_found')
        with self.assertRaises(ChannelUnavailable):
            self.queue._execute_google(self.job, recovery=True)
        self.channel.submit.assert_called_once()
        self.channel.recover.assert_called_once_with('org', self.record.task_id, self.record.task_id)
        self.assertEqual(self.store.get(self.record.task_id).status, 'running')

    def test_crash_after_claim_before_submit_is_read_only(self):
        self.assertEqual(self.store.recover_hanging_tasks(), 0)
        self.channel.recover.side_effect = ChannelUnavailable('not_found')
        with self.assertRaises(ChannelUnavailable):
            self.queue._execute_google(self.job, recovery=True)
        self.channel.submit.assert_not_called()

    def test_completed_collection_reuses_artifact_after_crash(self):
        # Exercise the local collection/recovery path with an isolated archive transport.
        archive = self.enterContext(patch('src.order_media.publish_original', return_value={
            'store_id': 'store-test', 'artifact_id': 'original-test', 'version_id': 'version-test',
        }))
        self.channel.submit.return_value = {'accepted': True, 'state': 'completed', 'call_id': 'call'}
        self.channel.recover.return_value = self.channel.submit.return_value
        png = io.BytesIO()
        Image.new('RGB', (512, 512), 'green').save(png, format='PNG')
        self.channel.result.return_value = (png.getvalue(), 'image/png')
        self.queue._execute_google(self.job)
        first = self.store.get(self.record.task_id)
        self.assertEqual(first.status, 'completed', first.error)
        self.assertTrue(first.artifact_id)
        self.assertEqual(archive.call_args.args[3], png.getvalue())
        self.store.update_status(first.task_id, 'running', phase='collecting')
        self.queue._execute_google(self.job, recovery=True)
        self.assertEqual(self.store.get(first.task_id).artifact_id, first.artifact_id)
        self.assertEqual(len(list(self.queue.artifacts.root_dir.rglob('*.png'))), 1)
        self.channel.submit.assert_called_once()

    def test_authority_mismatch_does_not_call_channel(self):
        self.authorize.return_value = {'organization_id': 'other'}
        with self.assertRaises(ChannelUnavailable):
            self.queue._execute_google(self.job)
        self.channel.submit.assert_not_called()
        self.channel.recover.assert_not_called()

    def test_rejected_call_is_failed(self):
        self.channel.submit.return_value = {'accepted': False, 'state': 'rejected'}
        self.queue._execute_google(self.job)
        self.assertEqual(self.store.get(self.record.task_id).status, 'failed')
        self.assertEqual(self.store.get(self.record.task_id).error, 'channel_call_failed')

    def test_failed_call_records_reason_code(self):
        self.channel.submit.return_value = {
            'accepted': True,
            'state': 'failed',
            'reason_code': 'image_safety',
        }
        self.queue._execute_google(self.job)
        rec = self.store.get(self.record.task_id)
        self.assertEqual(rec.status, 'failed')
        self.assertEqual(rec.error, 'channel_call_failed: image_safety')

    def test_prepare_uses_authorizer_and_rejects_supplied_authority(self):
        params = {'action': 'generate', 'prompt': 'test'}
        prepared = self.queue.prepare('gemini', 'project-test', params)
        self.assertEqual(prepared['channel_runtime'], 'google-channel-v1')
        self.authorize.assert_called_once_with('project-test', None)
        with self.assertRaises(ValueError):
            self.queue.prepare('gemini', 'project-test', params | {'channel_authority': {'organization_id': 'other'}})
        for amount in (None, '1', 1, '-1', 'NaN', 'Infinity', '0', '1e100'):
            with self.subTest(amount=amount), self.assertRaises(ValueError):
                self.queue.prepare('gemini', 'project-test', params | {'budget_limit': amount})

    def test_google_channel_forwards_aspect_ratio_and_reference_artifacts(self):
        ref = self.queue.artifacts.create_from_bytes(
            project_id='project-test',
            filename='ref.png',
            data=b'\x89PNG\r\n\x1a\nref-bytes',
            media_type='image/png',
        )
        params = {
            'action': 'generate',
            'prompt': 'vertical portrait with identity reference',
            'aspect_ratio': '9:16',
            'reference_artifact_ids': [ref.artifact_id],
            'channel_runtime': 'google-channel-v1',
            'channel_authority': {'organization_id': 'org', 'user_id': 'user'},
        }
        rec = self.store.create('project-test', 'op-ref-ar', 'gemini', params)
        self.store.claim_task(rec.task_id)
        self.channel.submit.return_value = {'accepted': True, 'state': 'completed', 'call_id': 'call-ref'}
        self.channel.result.return_value = (b'\x89PNG\r\n\x1a\nout', 'image/png')

        job = TaskJob(rec.task_id, 'project-test', 'gemini', 'generate', params)
        self.queue._execute_google(job)

        self.channel.submit.assert_called_once()
        submitted_payload = self.channel.submit.call_args.args[4]
        self.assertEqual(submitted_payload['aspect_ratio'], '9:16')
        self.assertEqual(submitted_payload['resolution'], '2k')
        self.assertEqual(len(submitted_payload['images']), 1)
        self.assertEqual(submitted_payload['images'][0]['mime_type'], 'image/png')

    def test_supported_gemini_models_allowed_and_unsupported_rejected(self):
        valid_models = {
            'gemini-nano-banana-3': 'gemini-nano-banana-3',
        }
        for m, expected in valid_models.items():
            with self.subTest(model=m):
                params = {'action': 'generate', 'prompt': 'test', 'model': m}
                prepared = self.queue.prepare('gemini', 'project-test', params)
                self.assertEqual(prepared['model'], expected)

        invalid_models = [
            'gemini-nano-banana-2.1', 'gemini-3.1-flash-lite-image', 'gemini-3.1-flash-image',
            'gemini-3-pro-image', 'gemini-2.5-flash-image', 'gemini-3-pro-image-preview',
            'gemini-3.1-flash-image-preview', 'imagen-4-ultra', 'imagen-4.0-ultra-generate-001', 'gemini-unknown-model', 'gpt-4o']
        for m in invalid_models:
            with self.subTest(invalid_model=m), self.assertRaises(ValueError):
                self.queue.prepare('gemini', 'project-test', {'action': 'generate', 'prompt': 'test', 'model': m})

    def test_capabilities_declares_supported_gemini_models_and_channel_catalog(self):
        caps = self.queue.capabilities()
        gemini_cap = next(e for e in caps['engines'] if e.get('engine') == 'gemini')
        self.assertEqual(gemini_cap.get('model'), 'gemini-nano-banana-3')
        self.assertEqual(
            gemini_cap.get('supported_models'),
            [
                'gemini-nano-banana-3',
            ],
        )
        self.assertEqual(
            [item['display_name'] for item in gemini_cap.get('model_catalog', [])],
            ['Nano Banana 3'],
        )
        self.channel.capabilities.return_value = {
            'schema_version': 1,
            'channel_id': 'google',
            'default_model_id': 'gemini-nano-banana-2.1',
            'capabilities': [
                {
                    'capability_id': 'image.generate.nano_banana_3',
                    'type': 'image',
                    'model_id': 'gemini-nano-banana-3',
                    'display_name': 'legacy upstream label',
                    'operation': 'image.generate',
                    'execution_state': 'enabled',
                    'output_summary': 'PNG 图像 · $0.0336/张',
                },
                {
                    'capability_id': 'image.generate.nano_banana_pro',
                    'type': 'image',
                    'model_id': 'gemini-3-pro-image',
                    'display_name': 'Nano Banana Pro',
                    'operation': 'image.generate',
                    'execution_state': 'enabled',
                    'output_summary': 'PNG 图像 · $0.134/张',
                },
            ],
        }
        live_caps = self.queue.capabilities()
        live_gemini = next(e for e in live_caps['engines'] if e.get('engine') == 'gemini')
        self.assertEqual(live_gemini['supported_models'], ['gemini-nano-banana-3'])
        self.assertEqual(live_gemini['model_catalog'][0]['display_name'], 'Nano Banana 3')
        self.assertEqual(live_gemini['model_catalog'][0]['output_summary'], 'PNG 图像 · $0.0336/张')

    def test_gemini_rejects_mask_and_inpaint(self):
        with self.assertRaises(ValueError):
            self.queue.prepare('gemini', 'project-test', {
                'action': 'inpaint',
                'prompt': 'test',
                'source_artifact_id': 'art-1',
                'mask_artifact_id': 'art-mask',
            })
        with self.assertRaises(ValueError):
            self.queue.prepare('gemini', 'project-test', {
                'action': 'edit',
                'prompt': 'test',
                'source_artifact_id': 'art-1',
                'mask_artifact_id': 'art-mask',
            })

    def test_recover_channel_unknown_transitions_failed_or_rejected_channel_calls(self):
        self.channel.submit.return_value = {'accepted': None, 'state': 'acceptance_unknown'}
        self.queue._execute_google(self.job)
        rec = self.store.get(self.record.task_id)
        self.assertEqual(rec.status, 'running')
        self.assertEqual(rec.phase, 'submission_unknown')

        self.channel.recover.return_value = {
            'accepted': True,
            'state': 'failed',
            'reason_code': 'image_safety',
        }
        self.queue._recover_channel_unknown(rec)
        after = self.store.get(self.record.task_id)
        self.assertEqual(after.status, 'failed')
        self.assertEqual(after.phase, 'failed')
        self.assertEqual(after.error, 'channel_call_failed: image_safety')


if __name__ == '__main__':
    unittest.main()
