"""Internal image channel transport. Callers persist intent before submit.

Organization comes from verified project authorization, never tool arguments.
Recovery only reads the original operation; a missing record is not permission
to submit again. This adapter does not own supplier credentials or retries.
"""
from __future__ import annotations

import base64
import io
from urllib.parse import quote, urlsplit

import httpx
from PIL import Image


class ChannelUnavailable(Exception):
    pass


def decode_receipt(content):
    """Reject duplicate keys before reading prices or binding an order identity."""
    import json

    def unique(pairs):
        obj = dict(pairs)
        if len(obj) != len(pairs):
            raise ValueError("duplicate receipt field")
        return obj

    try:
        value = json.loads(content, object_pairs_hook=unique)
    except (ValueError, RecursionError):
        raise ChannelUnavailable("channel_response_unavailable") from None
    if not isinstance(value, dict):
        raise ChannelUnavailable("channel_response_unavailable")
    return value


class ChannelRejected(ChannelUnavailable):
    """The authenticated channel answered with a structured refusal that is
    raised before any provider request (verified for apimart, chatgpt, google,
    grok channels): the call was never admitted and can be failed safely."""

    def __init__(self, code):
        super().__init__(code)
        self.code = code


# idempotency_conflict means another call already owns this operation id.
_NON_ADMISSION_EXCLUDED = frozenset({'idempotency_conflict'})


def _rejection_code(status, content):
    try:
        value = decode_receipt(content)
    except ChannelUnavailable:
        return None
    if ("call_id" in value or "accepted" in value and value["accepted"] is not False
            or "state" in value and value["state"] != "rejected"):
        return None
    error = value.get('error')
    if status in (400, 409, 422) and isinstance(error, str) and error and error not in _NON_ADMISSION_EXCLUDED:
        return error
    if status == 503 and value.get('accepted') is False and value.get('state') == 'rejected':
        return error if isinstance(error, str) and error else 'channel_unavailable'
    return None


class ChannelEmptyResult(ChannelUnavailable):
    """Raised when the upstream channel completed without returning any image."""
    pass


class ImageChannel:
    def __init__(self, endpoint: str, token: str, client: httpx.Client):
        parsed = urlsplit(endpoint)
        if (parsed.scheme not in {'http', 'https'} or not parsed.hostname
                or parsed.username or parsed.password or parsed.query or parsed.fragment
                or parsed.path not in {'', '/'} or len(token) < 32):
            raise ValueError('invalid_channel_configuration')
        self.endpoint = endpoint.rstrip('/')
        self.token = token
        self.client = client

    def _request(self, method, path, organization, payload=None, *, timeout: float = 320):
        if not organization or any(c in organization for c in '\r\n'):
            raise ValueError('verified_organization_required')
        try:
            with self.client.stream(method, self.endpoint + path, headers={
                'Authorization': 'Bearer ' + self.token,
                'X-Organization-ID': organization, 'X-Caller-ID': 'image-mcp',
            }, json=payload, timeout=timeout, follow_redirects=False) as response:
                if path == "/v1/budget" and response.status_code in (401, 403):
                    raise ChannelRejected("authorization_required" if response.status_code == 401 else "forbidden")
                content = bytearray()
                for chunk in response.iter_bytes():
                    content.extend(chunk)
                    if len(content) > 96 * 1024 * 1024:
                        raise ChannelUnavailable('channel_response_too_large')
                # Do not trust arbitrary HTTP failures as proof of non-acceptance.
                if response.status_code != 200:
                    code = _rejection_code(response.status_code, content) if method == 'POST' and path == '/v1/calls' else None
                    if code:
                        raise ChannelRejected(code)
                    raise ChannelUnavailable('channel_response_unavailable')
            return decode_receipt(content)
        except (httpx.HTTPError, ValueError):
            raise ChannelUnavailable('channel_response_unavailable') from None

    @staticmethod
    def _status(value, task_id):
        state = value.get('state')
        accepted = value.get('accepted')
        if (type(value.get('schema_version')) is not int or value['schema_version'] != 1
                or value.get('task_id') != task_id
                or not isinstance(value.get('call_id'), str) or not value['call_id'].strip()
                or 'accepted' not in value or not (
                    (state == 'acceptance_unknown' and accepted is None)
                    or (state == 'rejected' and accepted is False)
                    or (state in ('queued', 'in_queue', 'in_progress', 'completed', 'failed') and accepted is True))):
            raise ChannelUnavailable('invalid_channel_response')
        return value

    def submit(self, organization, task_id, operation_id, model_id, payload,
               account_id=None):
        try:
            return self._status(self._request('POST', '/v1/calls', organization, {
                'task_id': task_id, 'idempotency_key': operation_id,
                'model_id': model_id, 'capability': 'image', 'payload': payload,
                'account_id': account_id,
            }), task_id)
        except ChannelRejected as exc:
            return {'task_id': task_id, 'call_id': None, 'accepted': False,
                    'state': 'rejected', 'reason_code': exc.code}
        except ChannelUnavailable:
            return {'task_id': task_id, 'call_id': None, 'accepted': None,
                    'state': 'acceptance_unknown'}

    def recover(self, organization, task_id, operation_id):
        return self._status(self._request('GET', '/v1/calls/by-idempotency/' +
                           quote(operation_id, safe=''), organization), task_id)

    def call_absent(self, organization, operation_id):
        """Read-only probe: True only when the authenticated channel answers a
        structured 404 ``call_not_found`` for this idempotency key, i.e. the
        channel never persisted (and therefore never admitted) the call.
        Transport errors and any other answer return False."""
        if not organization or any(c in organization for c in '\r\n'):
            raise ValueError('verified_organization_required')
        response = self.client.get(
            self.endpoint + '/v1/calls/by-idempotency/' + quote(operation_id, safe=''),
            headers={'Authorization': 'Bearer ' + self.token,
                     'X-Organization-ID': organization, 'X-Caller-ID': 'image-mcp'},
            timeout=10.0, follow_redirects=False)
        if response.status_code != 404:
            return False
        try:
            receipt = decode_receipt(response.content)
        except ChannelUnavailable:
            return False
        # Python channels and the Go channel use distinct error envelopes.
        return (receipt == {"error": "call_not_found"} or
                (type(receipt.get("schema_version")) is int and
                 receipt == {"schema_version": 1, "error": {"code": "call_not_found"}}))

    def cleanup_unknown(self, organization, operation_ids=None):
        payload = {'operation_ids': list(operation_ids)} if operation_ids is not None else {}
        return self._request('POST', '/v1/calls/cleanup-unknown', organization, payload)

    def capabilities(self, organization='system-capabilities'):
        value = self._request('GET', '/v1/capabilities', organization, timeout=3.0)
        if (value.get('schema_version') != 1
                or not isinstance(value.get('channel_id'), str)
                or not isinstance(value.get('capabilities'), list)):
            raise ChannelUnavailable('invalid_channel_capabilities')
        return value

    @staticmethod
    def _decode_image_entry(output):
        data = base64.b64decode(output['data'], validate=True)
        with Image.open(io.BytesIO(data)) as decoded:
            if Image.MIME.get(decoded.format) != output['mime_type']:
                raise ValueError()
            decoded.verify()
        return data, output['mime_type']

    def results(self, organization, task_id, call_id):
        value = self._status(self._request('GET', '/v1/calls/' +
                            quote(call_id, safe='') + '/result', organization), task_id)
        if value['call_id'] != call_id or value.get('state') != 'completed' or value['accepted'] is not True:
            raise ChannelUnavailable('result_not_available')
        try:
            raw_list = value.get('images')
            if (not isinstance(raw_list, list) or not raw_list) and isinstance(value.get('image'), dict):
                nested_list = value['image'].get('images')
                if isinstance(nested_list, list) and nested_list:
                    raw_list = nested_list
            if isinstance(raw_list, list):
                if not raw_list:
                    if value.get('image'):
                        decoded_images = [self._decode_image_entry(value['image'])]
                    else:
                        raise ChannelEmptyResult('missing_final_image')
                else:
                    decoded_images = [self._decode_image_entry(item) for item in raw_list]
            elif value.get('image'):
                decoded_images = [self._decode_image_entry(value['image'])]
            else:
                raise ChannelEmptyResult('missing_final_image')
            meta = {}
            attempts = value.get('upstream_request_count')
            if type(attempts) is int and attempts > 0:
                meta['upstream_request_count'] = attempts
            if isinstance(value.get('session_id'), str) and value['session_id']:
                meta['session_id'] = value['session_id']
            if isinstance(value.get('provider_response_id'), str) and value['provider_response_id']:
                meta['provider_response_id'] = value['provider_response_id']
            if isinstance(value.get('provider_request_id'), str) and value['provider_request_id']:
                meta['provider_request_id'] = value['provider_request_id']
            return decoded_images, meta
        except ChannelEmptyResult:
            raise
        except (KeyError, TypeError, ValueError, OSError, Image.DecompressionBombError):
            raise ChannelUnavailable('invalid_channel_image') from None

    def result(self, organization, task_id, call_id):
        decoded_images, _ = self.results(organization, task_id, call_id)
        return decoded_images[0]
