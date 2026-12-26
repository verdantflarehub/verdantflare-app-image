import json
import ssl
import tempfile
import unittest
import uuid
from pathlib import Path
from unittest.mock import patch

import httpx

from src.channel_authority import CALLER, authorize, create_client


class ChannelAuthorityTests(unittest.TestCase):
    def test_read_only_quote_requires_matching_project_access(self):
        actor = dict(user_id="u", organization_id="o")
        calls = []

        def handle(req):
            calls.append(req.url.path)
            self.assertEqual(req.headers["X-User-Id"], "u")
            self.assertEqual(req.headers["X-Organization-Id"], "o")
            self.assertEqual(req.headers["Authorization"], "Bearer test")
            body = json.loads(req.content)
            if req.url.path == "/internal/v1/project/open":
                self.assertEqual(body, {"project_id": "p", "require_write": True})
                return httpx.Response(200, json={})
            self.assertEqual(req.url.path, "/internal/v1/project/budget_access")
            self.assertEqual(body["project_id"], "p")
            basis = dict(operation="open", count=1, require_write=body.get("require_write", False))
            quote = dict(tool="project.open", status="free", items=[], points=None, reason=None, basis=basis)
            headers = {"X-Request-Id": req.headers["X-Request-Id"]}
            mutate(headers, quote, basis)
            return httpx.Response(200, json=quote, headers=headers)

        env = dict(IMAGE_PROJECT_SERVICE_URL="https://project", IMAGE_PROJECT_SERVICE_TOKEN="test")
        with patch.dict("os.environ", env), httpx.Client(transport=httpx.MockTransport(handle)) as client:
            mutate = lambda *args: None
            for write in (True, False):
                self.assertEqual(authorize(client, "p", actor, require_write=write, quote=True), actor)
            for mutate in (lambda e, r, b: e.clear(), lambda e, r, b: r.update(status="unknown"),
                           lambda e, r, b: b.pop("require_write"), lambda e, r, b: b.update(require_write=False),
                           lambda e, r, b: b.update(require_write=1)):
                with self.assertRaises(ValueError):
                    authorize(client, "p", actor, quote=True)
            self.assertEqual(calls, ["/internal/v1/project/budget_access"] * 7)
            self.assertEqual(authorize(client, "p", actor), actor)
            self.assertEqual(calls[-1], "/internal/v1/project/open")

    def test_tls_client_keeps_certificate_and_hostname_verification(self):
        contexts = []
        factory = ssl.create_default_context

        def context():
            value = factory()
            contexts.append(value)
            return value

        with patch.dict('os.environ', {'IMAGE_PROJECT_CA_FILE': '', 'IMAGE_PROJECT_CA_PEM': '', 'HTTPS_PROXY': 'http://127.0.0.1:1'}):
            with patch('src.channel_authority.ssl.create_default_context', side_effect=context):
                with create_client() as client:
                    self.assertFalse(client.trust_env)
                    self.assertFalse(client.follow_redirects)
        self.assertTrue(contexts[0].check_hostname)
        self.assertEqual(contexts[0].verify_mode, ssl.CERT_REQUIRED)

    def test_invalid_ca_fails_without_unverified_fallback(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'ca.pem'
            for exists in (False, True):
                if exists:
                    path.write_text('not a certificate')
                with self.subTest(exists=exists), patch.dict('os.environ', {'IMAGE_PROJECT_CA_FILE': str(path)}):
                    with self.assertRaises(OSError):
                        create_client()

    def test_invalid_inline_ca_fails_closed(self):
        with patch.dict('os.environ', {'IMAGE_PROJECT_CA_FILE': '', 'IMAGE_PROJECT_CA_PEM': 'invalid PEM'}):
            with self.assertRaises(ssl.SSLError):
                create_client()

    def test_verified_actor_and_project_write_permission(self):
        def handle(request):
            self.assertEqual(json.loads(request.content), {'project_id': 'project', 'require_write': True})
            self.assertEqual(request.headers['x-organization-id'], 'org')
            self.assertEqual(uuid.UUID(request.headers['x-request-id']).version, 7)
            return httpx.Response(200, json={})
        with patch.dict('os.environ', {'IMAGE_PROJECT_SERVICE_URL': 'http://project', 'IMAGE_PROJECT_SERVICE_TOKEN': 'internal'}):
            with httpx.Client(transport=httpx.MockTransport(handle)) as client:
                context = CALLER.set({'user_id': 'user', 'organization_id': 'org'})
                try:
                    self.assertEqual(authorize(client, 'project'), CALLER.get())
                finally:
                    CALLER.reset(context)

    def test_read_permission_omits_optional_zero_and_still_denies(self):
        def handle(request):
            body = json.loads(request.content)
            # Project strictjson rejects explicit optional zero values.
            if 'require_write' in body:
                return httpx.Response(400)
            self.assertEqual(body, {'project_id': 'project'})
            return httpx.Response(status)
        with patch.dict('os.environ', {'IMAGE_PROJECT_SERVICE_URL': 'http://project', 'IMAGE_PROJECT_SERVICE_TOKEN': 'internal'}):
            with httpx.Client(transport=httpx.MockTransport(handle)) as client:
                actor = {'user_id': 'user', 'organization_id': 'org'}
                status = 200
                self.assertEqual(authorize(client, 'project', actor, require_write=False), actor)
                status = 403
                with self.assertRaisesRegex(ValueError, 'project_access_denied'):
                    authorize(client, 'project', actor, require_write=False)

    def test_no_identity_no_request(self):
        def unexpected(request):
            self.fail('unverified request reached Project')
        with httpx.Client(transport=httpx.MockTransport(unexpected)) as client:
            with self.assertRaisesRegex(ValueError, 'verified_studio_identity_required'):
                authorize(client, 'project')

    def test_denied_and_redirect_never_authorize(self):
        for status in (401, 403, 404, 307, 500):
            with self.subTest(status=status), patch.dict('os.environ', {
                'IMAGE_PROJECT_SERVICE_URL': 'http://project', 'IMAGE_PROJECT_SERVICE_TOKEN': 'internal'}):
                with httpx.Client(transport=httpx.MockTransport(lambda request: httpx.Response(status))) as client:
                    with self.assertRaises(ValueError):
                        authorize(client, 'project', {'user_id': 'user', 'organization_id': 'org'})
