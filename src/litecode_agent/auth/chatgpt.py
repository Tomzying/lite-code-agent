"""Public-client OAuth for local ChatGPT plan usage."""

import base64
import hashlib
import secrets
import time
import webbrowser
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlencode, urlsplit

import jwt
import requests
from pydantic import BaseModel, ConfigDict, Field, SecretStr

from litecode_agent.auth import Credentials
from litecode_agent.auth.storage import CredentialStore

RESOURCE = "https://api.openai.com/v1"
SCOPE = "openid profile email offline_access resource.invoke chatgpt.tokens.use.direct"
DIRECT_SCOPE = "chatgpt.tokens.use.direct"


@dataclass(frozen=True)
class OAuthEndpoints:
    issuer: str = "https://auth.openai.com"
    authorize: str = "https://auth.openai.com/api/accounts/authorize"
    token: str = "https://auth.openai.com/api/accounts/oauth/token"
    jwks: str = "https://auth.openai.com/.well-known/jwks.json"


class TokenResponse(BaseModel):
    model_config = ConfigDict(hide_input_in_errors=True)
    access_token: SecretStr = Field(min_length=1)
    refresh_token: SecretStr = Field(min_length=1)
    id_token: SecretStr | None = None
    token_type: str = "Bearer"
    expires_in: int = Field(gt=0)
    scope: str


def validate_identity(token: str, client_id: str, nonce: str, endpoints: OAuthEndpoints) -> dict:
    key = jwt.PyJWKClient(endpoints.jwks, timeout=15).get_signing_key_from_jwt(token)
    claims = jwt.decode(token, key.key, algorithms=["RS256"], audience=client_id, issuer=endpoints.issuer,
                        options={"require": ["sub", "exp", "iat", "nonce"]}, leeway=5)
    if not secrets.compare_digest(str(claims["nonce"]), nonce) or not isinstance(claims["sub"], str) or not claims["sub"]:
        raise ValueError("ChatGPT identity or nonce could not be verified")
    return claims


def token_request(endpoints: OAuthEndpoints, data: dict) -> TokenResponse:
    response = requests.post(endpoints.token, data=data, timeout=30, allow_redirects=False)
    if response.status_code != 200:
        raise ValueError(f"ChatGPT authorization failed (HTTP {response.status_code}); use /login to reconnect")
    token = TokenResponse.model_validate(response.json())
    if DIRECT_SCOPE not in token.scope.split() or token.token_type.lower() != "bearer":
        raise ValueError("ChatGPT plan usage was not granted. Reconnect and enable plan usage")
    return token


def token_record(token: TokenResponse) -> dict:
    return {"access_token": token.access_token.get_secret_value(),
            "refresh_token": token.refresh_token.get_secret_value(),
            "expires_at": time.time() + token.expires_in,
            "scopes": token.scope.split()}


def callback_result(query: dict[str, list[str]], state: str, client_id: str | None) -> tuple[str, str]:
    if not secrets.compare_digest(query.get("state", [""])[0], state):
        raise ValueError("ChatGPT OAuth state mismatch")
    if "error" in query:
        raise ValueError("ChatGPT authorization was declined; the existing connection is unchanged")
    issued = query.get("client_id", [client_id or ""])[0]
    code = query.get("code", [""])[0]
    if not code or not issued or issued == "dynamic_agent_client" or (client_id and issued != client_id):
        raise ValueError("ChatGPT callback has an invalid authorization code or client ID")
    return code, issued


def login(profile: str = "default", *, directory: Path | None = None, endpoints: OAuthEndpoints = OAuthEndpoints(),
          open_browser: Callable[[str], object] = webbrowser.open, notify: Callable[[str], object] = print,
          timeout: float = 180) -> None:
    store = CredentialStore(directory)
    original = store.load(profile)
    state, nonce, verifier = (secrets.token_urlsafe(48) for _ in range(3))
    challenge = base64.urlsafe_b64encode(hashlib.sha256(verifier.encode()).digest()).rstrip(b"=").decode()
    received: list[dict] = []

    class Callback(BaseHTTPRequestHandler):
        def handle(self) -> None:
            self.connection.settimeout(2)
            super().handle()

        def do_GET(self) -> None:
            parsed = urlsplit(self.path)
            query = parse_qs(parsed.query)
            valid = parsed.path == "/auth/callback" and secrets.compare_digest(query.get("state", [""])[0], state)
            self.send_response(200 if valid else 400)
            self.send_header("Content-Type", "text/plain; charset=utf-8")
            self.end_headers()
            self.wfile.write(b"Return to litecode to finish sign-in." if valid else b"Invalid sign-in callback.")
            if valid and not received:
                received.append(query)

        def log_message(self, format: str, *args) -> None:
            pass

    with HTTPServer(("127.0.0.1", 0), Callback) as server:
        server.timeout = 0.25
        redirect = f"http://127.0.0.1:{server.server_port}/auth/callback"
        params = {"client_id": original.get("client_id", "dynamic_agent_client"),
                  "ext_agent_host_id": store.host_id(), "response_type": "code", "redirect_uri": redirect,
                  "scope": SCOPE, "resource": RESOURCE, "state": state, "nonce": nonce,
                  "code_challenge": challenge, "code_challenge_method": "S256"}
        if not original.get("client_id"):
            params["agent_name_hint"] = "lite-code-agent"
        elif original.get("id_token"):
            params["id_token_hint"] = original["id_token"]
        url = endpoints.authorize + "?" + urlencode(params)
        notify("Continue with ChatGPT in your browser. Waiting for authorization...")
        open_browser(url)
        deadline = time.monotonic() + timeout
        while not received and time.monotonic() < deadline:
            server.handle_request()
        if not received:
            raise TimeoutError("ChatGPT sign-in timed out; run /login again")
    code, client_id = callback_result(received[0], state, original.get("client_id"))
    token = token_request(endpoints, {"grant_type": "authorization_code", "client_id": client_id,
                                    "code": code, "code_verifier": verifier, "redirect_uri": redirect,
                                    "resource": RESOURCE})
    if token.id_token is None:
        raise ValueError("ChatGPT authorization did not return an ID token")
    identity = validate_identity(token.id_token.get_secret_value(), client_id, nonce, endpoints)
    if original.get("subject") and original["subject"] != identity["sub"]:
        raise ValueError("ChatGPT account changed; use another profile to add this account")
    with store.lock(profile):
        store.save(profile, token_record(token) | {"client_id": client_id, "subject": identity["sub"],
                   "email": identity.get("email", ""), "id_token": token.id_token.get_secret_value()})
    notify("Connected. Using ChatGPT plan. Manage usage: https://chatgpt.com/settings/usage")


class ChatGPTCredential:
    def __init__(self, profile: str, *, directory: Path | None = None, endpoints: OAuthEndpoints = OAuthEndpoints()):
        self.profile = profile
        self.store = CredentialStore(directory)
        self.endpoints = endpoints

    def resolve(self) -> Credentials:
        with self.store.lock(self.profile):
            data = self.store.load(self.profile)
            if not data.get("refresh_token") or DIRECT_SCOPE not in data.get("scopes", []):
                raise ValueError("ChatGPT is disconnected. Use /login or litecode-extra auth login")
            if data.get("expires_at", 0) <= time.time() + 180:
                token = token_request(self.endpoints, {"grant_type": "refresh_token", "client_id": data["client_id"],
                                      "refresh_token": data["refresh_token"], "resource": RESOURCE})
                data |= token_record(token)
                self.store.save(self.profile, data)
            return Credentials(token=SecretStr(data["access_token"]))


def logout(profile: str = "default", *, directory: Path | None = None,
           endpoints: OAuthEndpoints = OAuthEndpoints(), notify: Callable[[str], object] = print) -> None:
    store = CredentialStore(directory)

    def revoke(data: dict) -> bool:
        discovery = requests.get(endpoints.issuer + "/.well-known/openid-configuration", timeout=10)
        if not discovery.ok:
            return False
        endpoint = discovery.json().get("revocation_endpoint", "")
        if not endpoint or (urlsplit(endpoint).scheme, urlsplit(endpoint).netloc) != (urlsplit(endpoints.issuer).scheme, urlsplit(endpoints.issuer).netloc):
            return False
        return requests.post(endpoint, data={"token": data["refresh_token"], "token_type_hint": "refresh_token",
                             "client_id": data["client_id"]}, timeout=10, allow_redirects=False).status_code == 200

    with store.lock(profile):
        data = store.load(profile)
        confirmed = not data.get("refresh_token")
        if not confirmed:
            with ThreadPoolExecutor(max_workers=1) as pool:
                for _ in range(2):
                    future = pool.submit(revoke, data)
                    if future.exception() is None and future.result():
                        confirmed = True
                        break
                    time.sleep(0.25)
        store.clear_tokens(profile)
    notify(f"Disconnected ChatGPT profile: {profile}")
    if not confirmed:
        notify("Local tokens cleared; remote revocation was not confirmed. Disconnect the app in ChatGPT Settings.")
