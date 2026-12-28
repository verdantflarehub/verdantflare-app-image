import base64
import asyncio
import io
import tempfile
import threading
import unittest
from pathlib import Path
from unittest.mock import Mock

from PIL import Image
from src.artifacts import ArtifactStore
from src.providers.channel import ChannelUnavailable, ImageChannel
from src.providers.codex import DEFAULT_IMAGE_MODEL
from src.queue import TaskJob, TaskQueueManager
from src.tasks import TaskStore


class ChatGPTChannelQueueTests(unittest.TestCase):
    def setUp(self):
        from tests.local_archive import install_station
        install_station(self, {"organization_id": "org", "user_id": "user"})
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        root = Path(temporary.name)
        self.tasks = TaskStore(root / 'tasks.db')
        self.artifacts = ArtifactStore(root / 'artifacts')
        self.channel = Mock()
        self.authorize = Mock(return_value={'organization_id': 'org', 'user_id': 'user'})
        self.legacy = Mock()
        self.queue = TaskQueueManager(self.tasks, self.artifacts, self.legacy, Mock(),
            google_authorize=self.authorize, chatgpt_channel=self.channel)
        self.channel.submit.return_value = {'accepted': True, 'state': 'completed', 'call_id': 'call'}
        self.channel.recover.return_value = self.channel.submit.return_value
        output = io.BytesIO()
        Image.new('RGB', (2, 3), 'red').save(output, format='PNG')
        self.image = output.getvalue()
        self.channel.result.return_value = (self.image, 'image/png')

    def job(self, **changes):
        params = self.queue.prepare('codex', 'project-test', {
            'action': 'generate', 'prompt': 'Original prompt', **changes})
        record = self.tasks.create('project-test', 'operation', 'codex', params)
        self.tasks.claim_task(record.task_id)
        return TaskJob(record.task_id, 'project-test', 'codex', params['action'], params)

    def test_generation_retains_model_size_quality_and_instructions(self):
        job = self.job(aspect_ratio='9:16', resolution='4k', quality='hd',
            background='transparent', instructions='Keep wording')
        self.assertEqual(job.params['channel_runtime'], 'chatgpt-channel-v1')
        self.queue._execute_channel(job)
        args = self.channel.submit.call_args.args
        self.assertEqual(args[:4], ('org', job.task_id, job.task_id, DEFAULT_IMAGE_MODEL))
        self.assertEqual(args[4], {'prompt': 'Original prompt', 'action': 'generate', 'images': [],
            'size': '1152x2048', 'prefer_4k': True, 'quality': 'hd',
            'background': 'transparent', 'instructions': 'Keep wording'})
        self.legacy.generate.assert_not_called()
        record = self.tasks.get(job.task_id)
        self.assertEqual(record.status, 'completed')
        self.assertEqual(self.artifacts.get(record.artifact_id, 'project-test').metadata['channel'], 'chatgpt')

    def test_square_resolution_size_mapping(self):
        params_2k = self.queue.prepare('codex', 'project-test', {
            'action': 'generate', 'prompt': 'Square 2k', 'aspect_ratio': '1:1', 'resolution': '2k'})
        rec_2k = self.tasks.create('project-test', 'op-sq-2k', 'codex', params_2k)
        self.tasks.claim_task(rec_2k.task_id)
        self.queue._execute_channel(TaskJob(rec_2k.task_id, 'project-test', 'codex', 'generate', params_2k))
        self.assertEqual(self.channel.submit.call_args.args[4]['size'], '2048x2048')

        params_1k = self.queue.prepare('codex', 'project-test', {
            'action': 'generate', 'prompt': 'Square 1k', 'aspect_ratio': '1:1', 'resolution': '1k'})
        rec_1k = self.tasks.create('project-test', 'op-sq-1k', 'codex', params_1k)
        self.tasks.claim_task(rec_1k.task_id)
        self.queue._execute_channel(TaskJob(rec_1k.task_id, 'project-test', 'codex', 'generate', params_1k))
        self.assertEqual(self.channel.submit.call_args.args[4]['size'], '1024x1024')

    def test_discovery_blocks_new_submission_but_allows_original_recovery(self):
        job = self.job()
        directory = Mock()
        directory.resolve.return_value = None
        self.queue.channel_directory = directory
        with self.assertRaisesRegex(ValueError, 'channel_discovery_unavailable'):
            self.queue._execute_channel(job)
        self.channel.submit.assert_not_called()
        self.assertIsNone(self.tasks.get(job.task_id).phase)
        self.queue._execute_channel(job, recovery=True)
        self.channel.recover.assert_called_once()
        self.channel.submit.assert_not_called()
        self.assertEqual(self.tasks.get(job.task_id).status, 'completed')

    def test_discovery_rejects_new_task_before_authorization(self):
        self.queue.channel_directory = Mock()
        self.queue.channel_directory.resolve.return_value = None
        with self.assertRaisesRegex(ValueError, 'channel_discovery_unavailable'):
            self.job()
        self.authorize.assert_not_called()

    def test_discovery_never_falls_back_to_legacy_when_channel_is_missing(self):
        self.queue.channel_directory = Mock()
        self.queue.chatgpt_channel = None
        with self.assertRaisesRegex(ValueError, 'channel_not_configured'):
            self.job()
        self.legacy.generate.assert_not_called()

    def test_edit_keeps_mask_separate_and_reference_order(self):
        sources = [self.artifacts.create_from_bytes('project-test', name + '.png', self.image)
                   for name in ('source', 'reference', 'mask')]
        job = self.job(action='edit', source_artifact_id=sources[0].artifact_id,
            reference_artifact_ids=[sources[1].artifact_id], mask_artifact_id=sources[2].artifact_id,
            size='1536x1024', resolution='4k', model='gpt-image-2')
        self.queue._execute_channel(job)
        args = self.channel.submit.call_args.args
        self.assertEqual(args[3], 'gpt-image-2')
        self.assertEqual(len(args[4]['images']), 2)
        self.assertEqual(base64.b64decode(args[4]['mask']['data']), self.image)
        self.assertEqual(args[4]['size'], '1536x1024')
        self.assertEqual(args[4]['quality'], 'auto')
        self.assertTrue(args[4]['prefer_4k'])
        self.legacy.edit.assert_not_called()

    def test_tampered_mask_is_rejected_before_sending(self):
        source = self.artifacts.create_from_bytes('project-test', 'source.png', self.image)
        mask = self.artifacts.create_from_bytes('project-test', 'mask.png', self.image)
        job = self.job(action='edit', source_artifact_id=source.artifact_id, mask_artifact_id=mask.artifact_id)
        self.artifacts.content_path(mask).write_bytes(b'changed')
        with self.assertRaisesRegex(ValueError, 'source_integrity_failed'):
            self.queue._execute_channel(job)
        self.channel.submit.assert_not_called()

    def test_inpaint_uses_masked_edit_without_rewriting_task(self):
        source = self.artifacts.create_from_bytes('project-test', 'source.png', self.image)
        mask = self.artifacts.create_from_bytes('project-test', 'mask.png', self.image)
        job = self.job(action='inpaint', source_artifact_id=source.artifact_id,
            mask_artifact_id=mask.artifact_id)
        self.queue._execute_channel(job)
        payload = self.channel.submit.call_args.args[4]
        self.assertEqual(payload['action'], 'edit')
        self.assertEqual(len(payload['images']), 1)
        self.assertEqual(base64.b64decode(payload['mask']['data']), self.image)
        self.assertEqual(self.tasks.get(job.task_id).request_params['action'], 'inpaint')
        self.assertEqual(self.tasks.get(job.task_id).status, 'completed')
        self.legacy.edit.assert_not_called()

    def test_restart_and_missing_channel_never_resubmit(self):
        job = self.job()
        self.channel.submit.return_value = {'accepted': None, 'state': 'acceptance_unknown'}
        self.queue._execute_channel(job)
        self.assertEqual(self.tasks.recover_hanging_tasks(), 0)
        self.channel.recover.side_effect = ChannelUnavailable('not_found')
        with self.assertRaises(ChannelUnavailable):
            self.queue._execute_channel(job, recovery=True)
        self.queue.chatgpt_channel = None
        with self.assertRaises(ChannelUnavailable):
            self.queue._execute_channel(job, recovery=True)
        self.channel.submit.assert_called_once()
        self.legacy.generate.assert_not_called()
        self.assertEqual(self.tasks.get(job.task_id).status, 'running')

    def test_completed_collection_is_idempotent(self):
        job = self.job()
        self.queue._execute_channel(job)
        first = self.tasks.get(job.task_id).artifact_id
        self.tasks.update_status(job.task_id, 'running', phase='collecting')
        self.queue._execute_channel(job, recovery=True)
        self.assertEqual(self.tasks.get(job.task_id).artifact_id, first)
        self.channel.submit.assert_called_once()

    def test_authority_is_verified_and_never_injected(self):
        with self.assertRaisesRegex(ValueError, 'reserved_channel_parameter'):
            self.job(channel_authority={'organization_id': 'foreign'})
        job = self.job()
        self.authorize.return_value = {'organization_id': 'foreign', 'user_id': 'user'}
        with self.assertRaises(ChannelUnavailable):
            self.queue._execute_channel(job)
        self.channel.submit.assert_not_called()

    def test_legacy_task_route_is_not_rewritten(self):
        self.queue.chatgpt_channel = None
        params = self.queue.prepare('codex', 'project-test', {'action': 'generate', 'prompt': 'test'})
        self.assertNotIn('channel_runtime', params)
        record = self.tasks.create('project-test', 'legacy', 'codex', params)
        self.tasks.claim_task(record.task_id)
        self.assertEqual(self.tasks.recover_hanging_tasks(), 1)
        self.assertEqual(self.tasks.get(record.task_id).status, 'running')
        self.assertEqual(self.tasks.get(record.task_id).phase, 'submission_unknown')
        self.assertFalse(self.tasks.claim_task(record.task_id))

    def test_capabilities_distinguish_channel_requirements_from_legacy(self):
        engines = {e['engine']: e for e in self.queue.capabilities()['engines']}
        self.assertEqual(engines['codex']['channel'], 'chatgpt')
        self.assertNotIn('budget_limit_required', engines['codex'])
        self.assertNotIn('budget_limit_required', engines['gemini'])
        self.queue.chatgpt_channel = None
        legacy = self.queue.capabilities()['engines'][0]
        self.assertNotIn('channel', legacy)
        self.assertNotIn('budget_limit_required', legacy)

    def test_generate_with_references_routes_to_edit_action_on_chatgpt_channel(self):
        source = self.artifacts.create_from_bytes('project-test', 'source.png', self.image, 'image/png')
        params = self.queue.prepare('codex', 'project-test', {
            'action': 'generate',
            'prompt': 'keep subject identity',
            'source_artifact_id': source.artifact_id,
            'aspect_ratio': '2:3',
        })
        record = self.tasks.create('project-test', 'gen-with-ref', 'codex', params)
        self.tasks.claim_task(record.task_id)
        self.channel.submit.return_value = {'accepted': True, 'state': 'completed', 'call_id': 'call-ref-edit'}
        self.channel.result.return_value = (self.image, 'image/png')
        self.queue._execute_channel(TaskJob(record.task_id, 'project-test', 'codex', 'generate', params))
        payload = self.channel.submit.call_args.args[4]
        self.assertEqual(payload['action'], 'edit')
        self.assertEqual(payload['size'], '1024x1536')
        self.assertEqual(len(payload['images']), 1)

    def test_four_concurrent_chatgpt_channel_jobs_execute_in_parallel_and_sync_limit(self):
        self.assertEqual(self.queue.chatgpt_gate.limit, 4)
        barrier = threading.Barrier(4, timeout=3)
        entered = []
        lock = threading.Lock()

        def concurrent_submit(org, task_id, op_id, model, payload, account_id):
            with lock:
                entered.append(task_id)
            barrier.wait()
            return {'accepted': True, 'state': 'completed', 'call_id': f'call-{task_id}', 'concurrent_limit': 12}

        self.channel.submit.side_effect = concurrent_submit
        self.channel.result.side_effect = lambda org, task_id, call_id: (self.image, 'image/png')

        jobs = []
        for idx in range(4):
            params = self.queue.prepare('codex', 'project-test', {
                'action': 'generate', 'prompt': f'Quad prompt {idx}'})
            rec = self.tasks.create('project-test', f'quad-op-{idx}', 'codex', params)
            self.tasks.claim_task(rec.task_id)
            jobs.append(TaskJob(rec.task_id, 'project-test', 'codex', 'generate', params))

        threads = [threading.Thread(target=self.queue._execute_channel, args=(j,)) for j in jobs]
        for t in threads:
            t.start()
        for t in threads:
            t.join(timeout=5)

        self.assertEqual(len(entered), 4)
        for j in jobs:
            self.assertEqual(self.tasks.get(j.task_id).status, 'completed')
        self.assertEqual(self.queue.chatgpt_gate.limit, 12)

    def test_recover_channel_unknown_transitions_chatgpt_failed_and_completed(self):
        job = self.job()
        self.channel.submit.return_value = {'accepted': None, 'state': 'acceptance_unknown'}
        self.queue._execute_channel(job)
        rec = self.tasks.get(job.task_id)
        self.assertEqual(rec.status, 'running')
        self.assertEqual(rec.phase, 'submission_unknown')

        self.channel.recover.return_value = {
            'accepted': True,
            'state': 'failed',
            'reason_code': 'image_safety',
            'error': {'code': 'image_safety', 'message': '抱歉，无法按原描述生成。'},
        }
        self.queue._recover_channel_unknown(rec)
        after = self.tasks.get(job.task_id)
        self.assertEqual(after.status, 'failed')
        self.assertEqual(after.phase, 'failed')
        self.assertEqual(after.error, 'channel_call_failed: image_safety: 抱歉，无法按原描述生成。')

    def test_session_fields_and_continue_from_task_id_forwarded_to_chatgpt_channel(self):
        self.channel.submit.return_value = {
            'accepted': True,
            'state': 'completed',
            'call_id': 'call-turn-1',
            'session_id': 'sess-mv-01',
            'provider_response_id': 'resp_turn_1',
        }
        job1 = self.job(session_id='sess-mv-01', session_mode='auto', allow_multi_image=True)
        self.queue._execute_channel(job1)
        payload1 = self.channel.submit.call_args.args[4]
        self.assertEqual(payload1['session_id'], 'sess-mv-01')
        self.assertEqual(payload1['session_mode'], 'auto')
        self.assertTrue(payload1['allow_multi_image'])
        rec1 = self.tasks.get(job1.task_id)
        art1 = self.artifacts.get(rec1.artifact_id, 'project-test')
        self.assertEqual(art1.metadata['session_id'], 'sess-mv-01')
        self.assertEqual(art1.metadata['provider_response_id'], 'resp_turn_1')

        # Second turn continues from task 1 without repeating session_id explicitly
        params2 = self.queue.prepare('codex', 'project-test', {
            'action': 'generate', 'prompt': 'Next frame',
            'continue_from_task_id': job1.task_id, 'session_mode': 'ws_native',
        })
        rec2 = self.tasks.create('project-test', 'op-turn-2', 'codex', params2)
        self.tasks.claim_task(rec2.task_id)
        self.queue._execute_channel(TaskJob(rec2.task_id, 'project-test', 'codex', 'generate', params2))
        payload2 = self.channel.submit.call_args.args[4]
        self.assertEqual(payload2['previous_call_id'], 'call-turn-1')
        self.assertEqual(payload2['session_id'], 'sess-mv-01')
        self.assertEqual(payload2['session_mode'], 'ws_native')

    def test_multi_image_channel_result_stores_primary_and_extra_artifacts(self):
        img2_buf = io.BytesIO()
        Image.new('RGB', (4, 4), 'blue').save(img2_buf, format='PNG')
        img2 = img2_buf.getvalue()
        real_channel = ImageChannel('https://chatgpt.example.invalid', 't' * 40, Mock())
        real_channel.submit = Mock(return_value={
            'accepted': True,
            'state': 'completed',
            'call_id': 'call-multi-1',
            'session_id': 'sess-multi',
            'provider_response_id': 'resp_multi',
        })
        real_channel.results = Mock(return_value=(
            [(self.image, 'image/png'), (img2, 'image/png')],
            {'session_id': 'sess-multi', 'provider_response_id': 'resp_multi'},
        ))
        self.queue.chatgpt_channel = real_channel
        job = self.job(session_id='sess-multi', allow_multi_image=True)
        self.queue._execute_channel(job)
        rec = self.tasks.get(job.task_id)
        primary = self.artifacts.get(rec.artifact_id, 'project-test')
        extra_ids = primary.metadata.get('extra_artifact_ids')
        self.assertEqual(len(extra_ids), 1)
        extra = self.artifacts.get(extra_ids[0], 'project-test')
        self.assertEqual(self.artifacts.content_path(extra).read_bytes(), img2)
        self.assertEqual(extra.metadata['session_id'], 'sess-multi')

    def test_recovery_cannot_reverse_confirmed_acceptance(self):
        job = self.job()
        self.channel.submit.return_value = dict(accepted=True, state="queued", call_id="call")
        self.queue._execute_channel(job)
        record = self.tasks.get(job.task_id)
        self.channel.recover.return_value = dict(accepted=False, state="rejected", call_id="call")
        with self.assertRaises(ChannelUnavailable):
            self.queue._recover_channel_unknown(record)
        with self.assertRaises(ChannelUnavailable):
            self.queue._execute_channel(job, recovery=True)
        self.assertEqual(self.tasks.get(job.task_id).phase, "channel_running")
        self.channel.recover.return_value = dict(accepted=True, state="failed", call_id="call")
        self.queue._recover_channel_unknown(record)
        self.assertEqual(self.tasks.get(job.task_id).status, "failed")
        self.channel.submit.assert_called_once()

    def test_diagnostic_does_not_decide_acceptance(self):
        job = self.job()
        receipt = dict(accepted=None, state="acceptance_unknown", call_id="call-timeout",
                       provider_request_id="remote", reason_code="upstream_timeout")
        self.channel.submit.return_value = receipt
        self.queue._execute_channel(job)
        for reason in ("upstream_timeout", "upstream_transport_error", "upstream_http_error",
                       "invalid_image_response", "request_preparation_failed", "proxy_unavailable"):
            self.channel.recover.return_value = dict(receipt, reason_code=reason)
            self.queue._recover_channel_unknown(self.tasks.get(job.task_id))
            rec = self.tasks.get(job.task_id)
            self.assertEqual((rec.status, rec.phase), ("running", "submission_unknown"))
            self.assertEqual(rec.request_params["channel_result_meta"]["provider_request_id"], "remote")
            self.assertEqual(self.channel.recover.call_args.args[1:], (job.task_id, job.task_id))
        self.channel.recover.return_value = dict(receipt, state="completed", accepted=True, reason_code=None)
        self.queue._recover_channel_unknown(rec)
        self.assertEqual(self.tasks.get(job.task_id).status, "completed")
        self.channel.submit.assert_called_once()
        self.legacy.generate.assert_not_called()


class ChannelWorkerFailureTests(unittest.IsolatedAsyncioTestCase):
    async def test_failures_preserve_submission_boundary(self):
        for failure in ('prepare', 'submit', 'collect'):
            with self.subTest(failure=failure), tempfile.TemporaryDirectory() as directory:
                root = Path(directory)
                tasks = TaskStore(root / 'tasks.db')
                channel = Mock()
                authority = {'organization_id': 'org', 'user_id': 'user'}
                authorize = Mock(return_value=authority)
                queue = TaskQueueManager(tasks, ArtifactStore(root / 'artifacts'), Mock(), Mock(),
                    chatgpt_channel=channel, google_authorize=authorize)
                params = queue.prepare('codex', 'project-test', {
                    'action': 'generate', 'prompt': 'test'})
                record = tasks.create('project-test', 'operation', 'codex', params)
                if failure == 'prepare':
                    authorize.side_effect = ValueError('project_access_denied')
                elif failure == 'submit':
                    channel.submit.side_effect = ChannelUnavailable('connection_lost')
                else:
                    channel.submit.return_value = {'accepted': True, 'state': 'completed', 'call_id': 'call'}
                    channel.result.side_effect = ChannelUnavailable('result_unavailable')
                queue._running = True
                worker = asyncio.create_task(queue._worker_loop(0))
                try:
                    await queue.enqueue(record.task_id, record.project_id, record.engine, 'generate', params)
                    await asyncio.wait_for(queue._queue.join(), timeout=5)
                finally:
                    queue._running = False
                    worker.cancel()
                    await asyncio.gather(worker, return_exceptions=True)
                result = tasks.get(record.task_id)
                if failure == 'prepare':
                    self.assertEqual((result.status, result.phase), ('failed', 'failed'))
                    self.assertEqual(result.error, 'channel_preparation_failed')
                    channel.submit.assert_not_called()
                elif failure == 'collect':
                    self.assertEqual((result.status, result.phase), ('failed', 'collection_failed'))
                    queue._recover_channel_task(result)
                    channel.result.assert_called_once()
                    channel.recover.assert_not_called()
                    channel.submit.assert_called_once()
                else:
                    self.assertEqual(result.status, 'running')
                    self.assertEqual(result.phase, 'submission_unknown')
                    channel.recover.side_effect = ChannelUnavailable('not_available')
                    with self.assertRaises(ChannelUnavailable):
                        queue._execute_channel(TaskJob(record.task_id, record.project_id,
                            record.engine, 'generate', params), recovery=True)
                    channel.submit.assert_called_once()


if __name__ == '__main__':
    unittest.main()
