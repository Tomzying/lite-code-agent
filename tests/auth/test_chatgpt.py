import hashlib
import json
import time
from base64 import urlsafe_b64encode
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from threading import Thread
from urllib.parse import parse_qs, urlsplit

import jwt
import pytest
import requests
from cryptography.hazmat.primitives.asymmetric import rsa

from litecode_agent.auth.chatgpt import (
    ChatGPTCredential,
    OAuthEndpoints,
    callback_result,
    login,
    logout,
    validate_identity,
)
from litecode_agent.auth.storage import CredentialStore


@pytest.fixture
def oauth_server():
    private = rsa.generate_private_key(public_exponent=65537, key_size=2048)
    state = {"mode": "ok", "refreshes": 0, "subject": "account-one", "private": private}

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            parsed = urlsplit(self.path)
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            if parsed.path == "/.well-known/openid-configuration":
                self.wfile.write(json.dumps({"revocation_endpoint": issuer + "/revoke"}).encode())
                return
            if parsed.path == "/jwks":
                self.wfile.write(json.dumps({"keys": [json.loads(jwt.algorithms.RSAAlgorithm.to_jwk(private.public_key())) | {"kid": "test"}]}).encode())
                return
            query = parse_qs(parsed.query)
            state["authorization"] = query
            requests.get(query["redirect_uri"][0], params={"code": "one-use-code", "state": query["state"][0],
                         "client_id": "oaiapp_local"}, timeout=5)
            self.wfile.write(b"{}")

        def do_POST(self):
            data = parse_qs(self.rfile.read(int(self.headers["Content-Length"])).decode())
            if self.path == "/revoke":
                state["revoked"] = data
                self.send_response(503 if state.get("revoke_failure") else 200)
                self.end_headers()
                return
            refresh = data["grant_type"] == ["refresh_token"]
            if refresh:
                state["refreshes"] += 1
            else:
                challenge = urlsafe_b64encode(hashlib.sha256(data["code_verifier"][0].encode()).digest()).rstrip(b"=").decode()
                assert challenge == state["authorization"]["code_challenge"][0]
                assert data["redirect_uri"] == state["authorization"]["redirect_uri"]
            claims = {"iss": issuer, "sub": state["subject"], "aud": "oaiapp_local", "iat": time.time(),
                      "exp": time.time() + 3600, "nonce": state["authorization"]["nonce"][0], "email": "local@example.test"}
            if state["mode"] == "nonce":
                claims["nonce"] = "wrong"
            token = jwt.encode(claims, private, algorithm="RS256", headers={"kid": "test"})
            state["id_token"] = token
            body = {"access_token": "access-secret", "refresh_token": "refresh-secret", "id_token": token,
                    "expires_in": 3600, "scope": "openid chatgpt.tokens.use.direct" if state["mode"] != "scope" else "openid"}
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(json.dumps(body).encode())

        def log_message(self, *args):
            pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    issuer = f"http://127.0.0.1:{server.server_port}"
    thread = Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield OAuthEndpoints(issuer, issuer + "/authorize", issuer + "/token", issuer + "/jwks"), state
    finally:
        server.shutdown()
        server.server_close()
        thread.join()


def browser(url):
    Thread(target=requests.get, args=(url,), kwargs={"timeout": 8}, daemon=True).start()


def test_login_refresh_logout_preserves_registration(oauth_server, tmp_path):
    endpoints, state = oauth_server
    notices = []
    login(directory=tmp_path, endpoints=endpoints, open_browser=browser, notify=notices.append)
    store = CredentialStore(tmp_path)
    assert store.load("default")["subject"] == "account-one"
    assert store.path("default").stat().st_mode & 0o777 == 0o600
    assert tmp_path.stat().st_mode & 0o777 == 0o700
    host = store.host_id()
    provider = ChatGPTCredential("default", directory=tmp_path, endpoints=endpoints)
    assert provider.resolve().token.get_secret_value() == "access-secret" and state["refreshes"] == 0
    store.save("default", store.load("default") | {"expires_at": 0})
    assert provider.resolve().token.get_secret_value() == "access-secret" and state["refreshes"] == 1
    assert "access-secret" not in repr(provider.resolve())
    login(directory=tmp_path, endpoints=endpoints, open_browser=browser, notify=notices.append)
    assert state["authorization"]["client_id"] == ["oaiapp_local"] and "agent_name_hint" not in state["authorization"]
    assert store.host_id() == host
    logout(directory=tmp_path, endpoints=endpoints, notify=notices.append)
    assert state["revoked"]["token"] == ["refresh-secret"]
    assert store.load("default") == {"client_id": "oaiapp_local", "subject": "account-one", "email": "local@example.test"}
    with pytest.raises(ValueError, match="disconnected"):
        provider.resolve()
    assert not any("secret" in notice for notice in notices)


@pytest.mark.parametrize(("mode",), [("nonce",), ("scope",)])  # noqa: PT006
def test_failed_login_does_not_replace_credentials(oauth_server, tmp_path, mode):
    endpoints, state = oauth_server
    login(directory=tmp_path, endpoints=endpoints, open_browser=browser, notify=lambda text: None)
    before = CredentialStore(tmp_path).load("default")
    state["mode"] = mode
    with pytest.raises(ValueError):
        login(directory=tmp_path, endpoints=endpoints, open_browser=browser, notify=lambda text: None)
    assert CredentialStore(tmp_path).load("default") == before
    state.update(mode="ok", subject="different-account")
    with pytest.raises(ValueError, match="account changed"):
        login(directory=tmp_path, endpoints=endpoints, open_browser=browser, notify=lambda text: None)
    assert CredentialStore(tmp_path).load("default") == before


def test_identity_and_callback_validation(oauth_server, tmp_path):
    endpoints, state = oauth_server
    login(directory=tmp_path, endpoints=endpoints, open_browser=browser, notify=lambda text: None)
    token = state["id_token"]
    with pytest.raises(jwt.InvalidAudienceError):
        validate_identity(token, "wrong-client", state["authorization"]["nonce"][0], endpoints)
    parts = token.split(".")
    claims = json.loads(jwt.utils.base64url_decode(parts[1])) | {"sub": "tampered"}
    parts[1] = jwt.utils.base64url_encode(json.dumps(claims).encode()).decode()
    with pytest.raises(jwt.InvalidSignatureError):
        validate_identity(".".join(parts), "oaiapp_local", state["authorization"]["nonce"][0], endpoints)
    for changes in ({"iss": "https://invalid.example"}, {"exp": time.time() - 60}, {"aud": "other-client"}):
        invalid = jwt.encode(claims | {"sub": "account-one"} | changes, state["private"], algorithm="RS256", headers={"kid": "test"})
        with pytest.raises(jwt.InvalidTokenError):
            validate_identity(invalid, "oaiapp_local", state["authorization"]["nonce"][0], endpoints)
    for query in ({"state": ["wrong"]}, {"state": ["valid"], "error": ["access_denied"]},
                  {"state": ["valid"], "code": ["code"], "client_id": ["other-client"]}):
        with pytest.raises(ValueError):
            callback_result(query, "valid", "oaiapp_local")
    assert callback_result({"state": ["valid"], "code": ["code"]}, "valid", "oaiapp_local") == ("code", "oaiapp_local")
    with pytest.raises(ValueError):
        CredentialStore(tmp_path).load("../escape")


def test_concurrent_refresh_uses_one_rotated_token(oauth_server, tmp_path):
    from concurrent.futures import ThreadPoolExecutor

    endpoints, state = oauth_server
    login(directory=tmp_path, endpoints=endpoints, open_browser=browser, notify=lambda text: None)
    store = CredentialStore(tmp_path)
    store.save("default", store.load("default") | {"expires_at": 0})
    with ThreadPoolExecutor(max_workers=3) as pool:
        pending = [pool.submit(ChatGPTCredential("default", directory=tmp_path, endpoints=endpoints).resolve) for _ in range(3)]
        assert all(future.result().token.get_secret_value() == "access-secret" for future in pending)
    assert state["refreshes"] == 1


def test_remote_revocation_failure_still_clears_local_tokens(oauth_server, tmp_path):
    endpoints, state = oauth_server
    login(directory=tmp_path, endpoints=endpoints, open_browser=browser, notify=lambda text: None)
    state["revoke_failure"] = True
    notices = []
    logout(directory=tmp_path, endpoints=endpoints, notify=notices.append)
    assert "access_token" not in CredentialStore(tmp_path).load("default")
    assert any("not confirmed" in notice for notice in notices)
