"""Bounded, read-only evidence for completed ChatGPT image executions."""
import hashlib


SUPPORTED_CODEX_PROOF_MODELS = {
    'gpt-image-2.6-sunburst',
    'gpt-image-2.6-flare',
    'gpt-image-2.5-sunburst',
    'gpt-image-2.5-flare',
}


def proof(task, artifacts, *, tasks_store=None):
    p = task.request_params
    if task.engine == "midjourney" and task.status == "completed" and task.artifact_id:
        outputs = []
        call_id = None
        for candidate in p.get("metadata", {}).get("candidates", []):
            artifact = artifacts.get(candidate["artifact_id"], task.project_id)
            meta = artifact.metadata
            if artifact.sha256 != candidate["sha256"] or meta.get("primary_task_id") != task.task_id or not meta.get("content_ref"):
                raise ValueError("execution_proof_not_ready")
            if call_id is not None and call_id != meta.get("channel_call_id"):
                raise ValueError("execution_proof_not_ready")
            call_id = meta["channel_call_id"]
            outputs.append(dict(meta["content_ref"], candidate_index=candidate["candidate_index"], sha256=artifact.sha256, size=artifact.size_bytes, mime=artifact.media_type))
        if len(outputs) != 4 or [o["candidate_index"] for o in outputs] != [0, 1, 2, 3]:
            raise ValueError("execution_proof_not_ready")
        return dict(schema_version=1, run_id=task.task_id, service_id="image", route="midjourney", state="succeeded", project_id=task.project_id, model_id=task.model, call_id=call_id, outputs=outputs)

    if task.engine == "google-flow" and task.status == "completed" and task.artifact_id:
        artifact = artifacts.get(task.artifact_id, task.project_id)
        meta = artifact.metadata
        if meta.get("engine") != task.engine or meta.get("task_id") != task.task_id or not meta.get("content_ref"):
            raise ValueError("execution_proof_not_ready")
        return {"schema_version": 1, "run_id": task.task_id, "service_id": "image", "route": task.engine,
                "state": "succeeded", "project_id": task.project_id, "model_id": task.model,
                "call_id": meta["channel_call_id"], "outputs": [dict(meta["content_ref"], sha256=artifact.sha256,
                                                                    size=artifact.size_bytes, mime=artifact.media_type)]}
    if (task.status != 'completed' or not task.artifact_id or task.engine != 'codex'
            or p.get('channel_runtime') != 'chatgpt-channel-v1'
            or task.model not in SUPPORTED_CODEX_PROOF_MODELS):
        raise ValueError('execution_proof_not_ready')
    prompt = p.get('prompt')
    if not isinstance(prompt, str) or not prompt:
        raise ValueError('execution_proof_not_ready')
    action = 'edit' if p.get('action') == 'inpaint' else p.get('action')
    if action not in {'generate', 'edit'}:
        raise ValueError('execution_proof_not_ready')

    def _fetch(artifact_id):
        a = artifacts.get(artifact_id, task.project_id)
        if a.project_id != task.project_id:
            raise ValueError('execution_proof_project_mismatch')
        return a

    def media(artifact_id):
        a = _fetch(artifact_id)
        return {'sha256': a.sha256, 'size': a.size_bytes, 'mime': a.media_type}

    ids = [p.get('source_artifact_id'), *(p.get('reference_artifact_ids') or []),
           *(p.get('reference_images') or [])]
    ids = list(dict.fromkeys(x for x in ids if x))
    if p.get('mask_artifact_id'):
        ids.append(p['mask_artifact_id'])
    input_media = [media(x) for x in ids]

    # Fetch primary output once, then enumerate all deduplicated extra outputs in stable order.
    primary_art = _fetch(task.artifact_id)
    primary_meta = getattr(primary_art, 'metadata', None)
    primary_meta = primary_meta if isinstance(primary_meta, dict) else {}
    req_meta = p.get('metadata') if isinstance(p.get('metadata'), dict) else {}

    ordered_output_ids = [task.artifact_id]
    seen_outputs = {task.artifact_id}

    def _push_output(aid):
        if isinstance(aid, str) and aid.strip() and aid.strip() not in seen_outputs:
            seen_outputs.add(aid.strip())
            ordered_output_ids.append(aid.strip())

    for cand in sorted(
        [c for c in (req_meta.get('candidates') or []) if isinstance(c, dict)],
        key=lambda c: c.get('candidate_index', 0),
    ):
        _push_output(cand.get('artifact_id'))
    if tasks_store is not None and hasattr(tasks_store, 'list_task_outputs'):
        for row in tasks_store.list_task_outputs(task.task_id):
            if row.get('state', 'committed') == 'committed':
                _push_output(row.get('artifact_id'))
    for extra_id in req_meta.get('extra_artifact_ids') or []:
        _push_output(extra_id)
    for extra_id in primary_meta.get('extra_artifact_ids') or []:
        _push_output(extra_id)

    outputs = []
    for idx, aid in enumerate(ordered_output_ids):
        art = primary_art if aid == task.artifact_id else _fetch(aid)
        entry = {'index': idx, 'artifact_id': aid, 'sha256': art.sha256, 'size': art.size_bytes, 'mime': art.media_type}
        outputs.append(entry)

    channel_meta = p.get('channel_result_meta') if isinstance(p.get('channel_result_meta'), dict) else {}
    call_id = channel_meta.get('channel_call_id') or primary_meta.get('channel_call_id')
    upstream_request_count = channel_meta.get('upstream_request_count')
    if upstream_request_count is None:
        upstream_request_count = primary_meta.get('upstream_request_count')
    provider_response_id = channel_meta.get('provider_response_id') or primary_meta.get('provider_response_id')

    size = {'16:9': '2048x1152', '9:16': '1152x2048', '1:1': '1024x1024',
            '4:3': '1792x1344', '3:4': '1344x1792'}.get(p.get('aspect_ratio'), p.get('size') or '2048x1152')
    parameters = {'action': action, 'size': size,
                  'prefer_4k': (p.get('resolution') or '2k').lower() == '4k',
                  'quality': p.get('quality') or ('high' if p.get('action') == 'generate' else 'auto'),
                  'background': p.get('background') or 'auto'}
    if p.get('instructions') is not None:
        parameters['instructions'] = p['instructions']
    proof_payload = {'schema_version': 1, 'service_id': 'image', 'run_id': task.task_id,
            'project_id': task.project_id, 'state': 'succeeded', 'model_id': task.model,
            'route': 'codex', 'prompt_sha256': hashlib.sha256(prompt.encode()).hexdigest(),
            'parameters': parameters, 'inputs': input_media,
            'received_count': len(outputs), 'outputs': outputs}
    if isinstance(call_id, str) and call_id:
        proof_payload['channel_call_id'] = call_id
    if isinstance(upstream_request_count, int) and not isinstance(upstream_request_count, bool):
        proof_payload['upstream_request_count'] = upstream_request_count
    if isinstance(provider_response_id, str) and provider_response_id:
        proof_payload['provider_response_id'] = provider_response_id
    return proof_payload
