import base64
import hashlib
import importlib
import json
import secrets
import time
from collections.abc import Callable, Iterator
from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, urlsplit

import httpx
import jwt
import ldap3
import pytest
from cryptography import x509
from cryptography.hazmat.primitives import hashes, serialization
from cryptography.hazmat.primitives.asymmetric import rsa
from cryptography.x509.oid import NameOID
from fastapi.testclient import TestClient
from jwt.algorithms import RSAAlgorithm
from pydantic import ValidationError
from signxml.signer import XMLSigner
from typer.testing import CliRunner

from nebulith.cli import app as cli_app
from nebulith.server import passwords
from nebulith.server.app import create_app
from nebulith.server.db import Database
from nebulith.server.settings import ServerSettings
from nebulith.server.sso.config import AuthConfig, LdapProvider, load_auth_config
from nebulith.server.sso.ldap import BindRefusedError
from nebulith.server.sso.saml import ASSERTION, PROTOCOL
from nebulith.server.sso.service import SingleSignOn, safe_next

etree: Any = importlib.import_module("lxml.etree")

PUBLIC_URL = "https://nebulith.test"
ISSUER = "https://idp.test"
SESSION = "__Host-nebulith_session"
BINDING = "__Host-nebulith_sso"
PASSWORD = "correct horse battery staple"
EXC_C14N = "http://www.w3.org/2001/10/xml-exc-c14n#"
ACS = f"{PUBLIC_URL}/api/v1/auth/saml/campus/acs"
SP_ENTITY = f"{PUBLIC_URL}/api/v1/auth/saml/campus/metadata"
IDP_ENTITY = "https://idp.campus.test/idp"


def _key() -> rsa.RSAPrivateKey:
    return rsa.generate_private_key(public_exponent=65537, key_size=2048)


class FakeOidc:
    """An OpenID provider answering through httpx.MockTransport."""

    def __init__(self) -> None:
        self.key = _key()
        self.kid = "key-1"
        self.claims: dict[str, Any] = {
            "sub": "u-123",
            "preferred_username": "Grace.Hopper",
            "name": "Grace Hopper",
            "groups": ["ml-admins", "vision"],
        }
        self.overrides: dict[str, Any] = {}
        self.pending: dict[str, dict[str, str]] = {}
        self.token_forms: list[dict[str, str]] = []

    def transport(self) -> httpx.MockTransport:
        return httpx.MockTransport(self.handle)

    def authorize(self, location: str) -> tuple[str, str]:
        query = {key: values[0] for key, values in parse_qs(urlsplit(location).query).items()}
        assert location.startswith(f"{ISSUER}/authorize?")
        assert query["code_challenge_method"] == "S256"
        assert query["redirect_uri"] == f"{PUBLIC_URL}/api/v1/auth/oidc/corp/callback"
        code = secrets.token_urlsafe(8)
        self.pending[code] = query
        return code, query["state"]

    def id_token(self, nonce: str, key: rsa.RSAPrivateKey | None = None, **claims: Any) -> str:
        now = int(time.time())
        payload = {
            "iss": ISSUER,
            "aud": "nebulith",
            "iat": now,
            "exp": now + 300,
            "nonce": nonce,
            **self.claims,
            **claims,
        }
        return jwt.encode(payload, key or self.key, algorithm="RS256", headers={"kid": self.kid})

    def handle(self, request: httpx.Request) -> Any:
        path = request.url.path
        if path == "/.well-known/openid-configuration":
            return httpx.Response(
                200,
                json={
                    "issuer": ISSUER,
                    "authorization_endpoint": f"{ISSUER}/authorize",
                    "token_endpoint": f"{ISSUER}/token",
                    "jwks_uri": f"{ISSUER}/jwks",
                    "userinfo_endpoint": f"{ISSUER}/userinfo",
                    "id_token_signing_alg_values_supported": ["RS256"],
                },
            )
        if path == "/jwks":
            jwk = json.loads(RSAAlgorithm.to_jwk(self.key.public_key()))
            return httpx.Response(200, json={"keys": [{**jwk, "kid": self.kid, "use": "sig"}]})
        if path == "/token":
            form = {key: values[0] for key, values in parse_qs(request.content.decode()).items()}
            self.token_forms.append(
                form | {"authorization": request.headers.get("authorization", "")}
            )
            query = self.pending.pop(form["code"], None)
            if query is None:
                return httpx.Response(400, json={"error": "invalid_grant"})
            digest = hashlib.sha256(form["code_verifier"].encode()).digest()
            challenge = base64.urlsafe_b64encode(digest).rstrip(b"=").decode()
            if challenge != query["code_challenge"]:
                return httpx.Response(400, json={"error": "invalid_grant"})
            token = self.overrides.pop("id_token", None) or self.id_token(
                query["nonce"], **self.overrides
            )
            return httpx.Response(200, json={"id_token": token, "access_token": "access"})
        if path == "/userinfo":
            return httpx.Response(200, json=self.claims)
        return httpx.Response(404)


DIRECTORY = {
    "cn=svc,dc=test": {"objectClass": ["person"], "userPassword": "svc-secret", "cn": "svc"},
    "uid=ada,ou=people,dc=test": {
        "objectClass": ["inetOrgPerson"],
        "uid": "ada",
        "cn": "Ada Lovelace",
        "userPassword": "analytical-engine",
        "memberOf": ["cn=ml-leads,ou=groups,dc=test"],
    },
}


def mock_ldap(provider: LdapProvider, user: str | None, password: str | None) -> Any:
    connection = ldap3.Connection(
        ldap3.Server("mock"), user=user, password=password, client_strategy=ldap3.MOCK_SYNC
    )
    for dn, attributes in DIRECTORY.items():
        connection.strategy.add_entry(dn, attributes)
    if not connection.bind():
        raise BindRefusedError(user or "anonymous")
    return connection


@dataclass
class Saml:
    key: rsa.RSAPrivateKey
    cert: x509.Certificate
    path: Path

    @property
    def key_pem(self) -> bytes:
        return self.key.private_bytes(
            serialization.Encoding.PEM,
            serialization.PrivateFormat.PKCS8,
            serialization.NoEncryption(),
        )

    @property
    def cert_pem(self) -> bytes:
        return self.cert.public_bytes(serialization.Encoding.PEM)


def _certificate(key: rsa.RSAPrivateKey) -> x509.Certificate:
    name = x509.Name([x509.NameAttribute(NameOID.COMMON_NAME, "idp.campus.test")])
    now = datetime.now(UTC)
    return (
        x509.CertificateBuilder()
        .subject_name(name)
        .issuer_name(name)
        .public_key(key.public_key())
        .serial_number(x509.random_serial_number())
        .not_valid_before(now - timedelta(days=1))
        .not_valid_after(now + timedelta(days=30))
        .sign(key, hashes.SHA256())
    )


@pytest.fixture(scope="module")
def saml_keys(tmp_path_factory: pytest.TempPathFactory) -> Saml:
    key = _key()
    cert = _certificate(key)
    path = tmp_path_factory.mktemp("saml") / "idp.pem"
    path.write_bytes(cert.public_bytes(serialization.Encoding.PEM))
    return Saml(key, cert, path)


def _instant(delta: float = 0) -> str:
    return (datetime.now(UTC) + timedelta(seconds=delta)).strftime("%Y-%m-%dT%H:%M:%SZ")


def _assertion(request_id: str, **changes: Any) -> str:
    values = {
        "issuer": IDP_ENTITY,
        "audience": SP_ENTITY,
        "recipient": ACS,
        "in_response_to": request_id,
        "not_after": _instant(300),
        "name_id": "jdoe@campus.test",
        "uid": "jdoe",
        **changes,
    }
    return (
        f'<saml:Assertion xmlns:saml="{ASSERTION}" ID="_a{secrets.token_hex(8)}" Version="2.0" '
        f'IssueInstant="{_instant()}">'
        f"<saml:Issuer>{values['issuer']}</saml:Issuer>"
        f"<saml:Subject><saml:NameID>{values['name_id']}</saml:NameID>"
        '<saml:SubjectConfirmation Method="urn:oasis:names:tc:SAML:2.0:cm:bearer">'
        f'<saml:SubjectConfirmationData Recipient="{values["recipient"]}" '
        f'InResponseTo="{values["in_response_to"]}" NotOnOrAfter="{values["not_after"]}"/>'
        "</saml:SubjectConfirmation></saml:Subject>"
        f'<saml:Conditions NotBefore="{_instant(-60)}" NotOnOrAfter="{values["not_after"]}">'
        f"<saml:AudienceRestriction><saml:Audience>{values['audience']}</saml:Audience>"
        "</saml:AudienceRestriction></saml:Conditions>"
        "<saml:AttributeStatement>"
        f'<saml:Attribute Name="uid"><saml:AttributeValue>{values["uid"]}</saml:AttributeValue>'
        "</saml:Attribute>"
        '<saml:Attribute Name="displayName"><saml:AttributeValue>Jane Doe</saml:AttributeValue>'
        "</saml:Attribute>"
        '<saml:Attribute Name="eduPersonAffiliation">'
        "<saml:AttributeValue>staff</saml:AttributeValue></saml:Attribute>"
        "</saml:AttributeStatement></saml:Assertion>"
    )


def _sign(keys: Saml, element: Any) -> Any:
    signer = XMLSigner(c14n_algorithm=EXC_C14N)
    return signer.sign(element, key=keys.key_pem, cert=keys.cert_pem.decode())


def _response(
    keys: Saml,
    request_id: str,
    *,
    sign: str = "assertion",
    signer: Saml | None = None,
    extra: str = "",
    tamper: Callable[[Any], None] | None = None,
    **changes: Any,
) -> str:
    assertion = etree.fromstring(_assertion(request_id, **changes))
    if sign == "assertion":
        assertion = _sign(signer or keys, assertion)
    if tamper is not None:
        tamper(assertion)
    response = etree.fromstring(
        f'<samlp:Response xmlns:samlp="{PROTOCOL}" xmlns:saml="{ASSERTION}" '
        f'ID="_r{secrets.token_hex(8)}" Version="2.0" IssueInstant="{_instant()}" '
        f'Destination="{ACS}" InResponseTo="{request_id}">'
        f"<saml:Issuer>{IDP_ENTITY}</saml:Issuer>"
        '<samlp:Status><samlp:StatusCode Value="urn:oasis:names:tc:SAML:2.0:status:Success"/>'
        f"</samlp:Status>{extra}</samlp:Response>"
    )
    response.append(assertion)
    if sign == "response":
        response = _sign(signer or keys, response)
    return base64.b64encode(etree.tostring(response)).decode()


def _config(saml_path: Path, **mapping: Any) -> AuthConfig:
    return AuthConfig.model_validate(
        {
            "public_url": PUBLIC_URL,
            "providers": [
                {
                    "id": "corp",
                    "kind": "oidc",
                    "label": "Company account",
                    "issuer": ISSUER,
                    "client_id": "nebulith",
                    "client_secret_env": "TEST_OIDC_SECRET",
                    "mapping": {
                        "roles": {"ML-Admins": "admin"},
                        "groups": {"vision": "vision-team"},
                        **mapping,
                    },
                },
                {
                    "id": "directory",
                    "kind": "ldap",
                    "label": "Directory",
                    "url": "ldaps://ldap.test",
                    "bind_dn": "cn=svc,dc=test",
                    "bind_password_env": "TEST_LDAP_PASSWORD",
                    "user_base": "ou=people,dc=test",
                    "mapping": {"roles": {"ml-leads": "maintainer"}},
                },
                {
                    "id": "campus",
                    "kind": "saml",
                    "label": "Campus login",
                    "idp_entity_id": IDP_ENTITY,
                    "idp_sso_url": "https://idp.campus.test/sso",
                    "idp_certificate": str(saml_path),
                    "username_attribute": "uid",
                },
            ],
        }
    )


@dataclass
class Browser:
    client: TestClient
    oidc: FakeOidc
    cookies: dict[str, str] = field(default_factory=dict[str, str])

    def get(self, path: str, **kwargs: Any) -> Any:
        return self._send("GET", path, **kwargs)

    def post(self, path: str, **kwargs: Any) -> Any:
        return self._send("POST", path, **kwargs)

    def _send(self, method: str, path: str, **kwargs: Any) -> Any:
        self.client.cookies.clear()
        cookie = "; ".join(f"{key}={value}" for key, value in self.cookies.items())
        headers = kwargs.pop("headers", {}) | ({"Cookie": cookie} if cookie else {})
        response = self.client.request(
            method, f"/api/v1{path}", headers=headers, follow_redirects=False, **kwargs
        )
        for name in (SESSION, BINDING):
            if name in response.cookies:
                self.cookies[name] = response.cookies[name]
        return response

    def start(self, provider: str, next_path: str = "/runs") -> Any:
        response = self.get(f"/auth/sso/{provider}/start", params={"next": next_path})
        assert response.status_code == 303, response.text
        return response

    def oidc_sign_in(self, next_path: str = "/runs") -> Any:
        location = self.start("corp", next_path).headers["location"]
        code, state = self.oidc.authorize(location)
        return self.get("/auth/oidc/corp/callback", params={"code": code, "state": state})

    def saml_request_id(self) -> str:
        location = self.start("campus").headers["location"]
        query = parse_qs(urlsplit(location).query)
        import zlib  # noqa: PLC0415

        xml = zlib.decompress(base64.b64decode(query["SAMLRequest"][0]), wbits=-15)
        request = etree.fromstring(xml)
        assert request.get("AssertionConsumerServiceURL") == ACS
        return request.get("ID")

    def session(self) -> dict[str, Any]:
        return self.get("/auth/session").json()


@pytest.fixture(autouse=True)
def cheap_hashing(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(passwords, "SCRYPT_N", 2**4)
    monkeypatch.setenv("TEST_OIDC_SECRET", "client-secret")
    monkeypatch.setenv("TEST_LDAP_PASSWORD", "svc-secret")


@pytest.fixture
def settings(tmp_path: Path, database_url: str | None) -> ServerSettings:
    return ServerSettings(
        data_dir=tmp_path / "server",
        runs_root=tmp_path / "runs",
        multi_user=True,
        database_url=database_url,
    )


def _browser(settings: ServerSettings, config: AuthConfig) -> Iterator[Browser]:
    oidc = FakeOidc()

    def sso(database: Database) -> SingleSignOn:
        return SingleSignOn(config, database, transport=oidc.transport(), ldap_connect=mock_ldap)

    with TestClient(create_app(settings, {}, sso=sso), base_url=PUBLIC_URL) as client:
        yield Browser(client, oidc)


@pytest.fixture
def browser(settings: ServerSettings, saml_keys: Saml) -> Iterator[Browser]:
    yield from _browser(settings, _config(saml_keys.path))


def _admin(settings: ServerSettings, browser: Browser) -> Browser:
    result = CliRunner().invoke(
        cli_app,
        ["users", "add", "root", "--role", "admin", "--password-stdin", *_where(settings)],
        input=f"{PASSWORD}\n",
    )
    assert result.exit_code == 0, result.output
    admin = Browser(browser.client, browser.oidc)
    response = admin.post("/auth/login", json={"username": "root", "password": PASSWORD})
    assert response.status_code == 200, response.text
    admin.cookies["csrf"] = response.json()["csrf_token"]
    return admin


def _where(settings: ServerSettings) -> list[str]:
    where = ["--data-dir", str(settings.data_dir)]
    return where + (["--database-url", settings.database_url] if settings.database_url else [])


def _audit(admin: Browser, action: str) -> list[dict[str, Any]]:
    csrf = admin.cookies.pop("csrf", "")
    try:
        return admin.get("/audit", params={"action": action}).json()
    finally:
        admin.cookies["csrf"] = csrf


def test_the_session_lists_the_providers(browser: Browser) -> None:
    session = browser.session()

    assert session["user"] is None
    assert session["password_login"] is True
    assert session["providers"] == [
        {"id": "corp", "kind": "oidc", "label": "Company account"},
        {"id": "directory", "kind": "ldap", "label": "Directory"},
        {"id": "campus", "kind": "saml", "label": "Campus login"},
    ]


def test_oidc_creates_an_account_with_mapped_role_and_groups(
    settings: ServerSettings, browser: Browser
) -> None:
    admin = _admin(settings, browser)
    csrf = admin.cookies.pop("csrf")
    created = admin.post(
        "/groups", json={"name": "vision-team", "members": []}, headers={"X-CSRF-Token": csrf}
    )
    assert created.status_code == 201, created.text

    start = browser.start("corp")
    binding = start.headers["set-cookie"]
    signed_in = browser.oidc_sign_in()
    session = browser.session()

    for attribute in ("HttpOnly", "Secure", "SameSite=none", "Path=/"):
        assert attribute.lower() in binding.lower()
    assert signed_in.status_code == 200, signed_in.text
    assert 'content="0;url=/runs"' in signed_in.text
    assert signed_in.headers["cache-control"] == "no-store"
    assert "samesite=strict" in signed_in.headers["set-cookie"].lower()
    assert session["user"] == {
        "username": "grace.hopper",
        "display_name": "Grace Hopper",
        "role": "admin",
        "groups": ["everyone", "vision-team"],
        "source": "corp",
    }
    assert browser.oidc.token_forms[-1]["authorization"].startswith("Basic ")
    assert "client_secret" not in browser.oidc.token_forms[-1]
    logins = _audit(admin, "auth.login")
    assert logins[0]["actor"] == "grace.hopper"
    assert logins[0]["details"] == {"provider": "corp"}
    assert _audit(admin, "user.created")[0]["details"]["subject"] == "u-123"


def test_oidc_keeps_roles_and_groups_in_step_with_the_provider(
    settings: ServerSettings, browser: Browser
) -> None:
    _admin(settings, browser)
    browser.oidc_sign_in()
    browser.oidc.claims["groups"] = []
    browser.oidc.claims["name"] = "Rear Admiral Hopper"
    browser.cookies.clear()
    browser.oidc_sign_in()

    user = browser.session()["user"]

    assert user["role"] == "user"
    assert user["display_name"] == "Rear Admiral Hopper"


@pytest.mark.parametrize(
    ("override", "message"),
    [
        ({"nonce": "other"}, "does not belong to this sign-in"),
        ({"aud": "someone-else"}, "rejected"),
        ({"iss": "https://evil.test"}, "rejected"),
        ({"exp": int(time.time()) - 3600}, "rejected"),
    ],
)
def test_oidc_rejects_id_tokens_that_do_not_fit(
    browser: Browser, override: dict[str, Any], message: str
) -> None:
    location = browser.start("corp").headers["location"]
    code, state = browser.oidc.authorize(location)
    nonce = browser.oidc.pending[code]["nonce"]
    browser.oidc.overrides["id_token"] = browser.oidc.id_token(
        override.pop("nonce", nonce), **override
    )

    response = browser.get("/auth/oidc/corp/callback", params={"code": code, "state": state})

    assert response.status_code == 401
    assert message in response.text
    assert SESSION not in browser.cookies


def test_oidc_rejects_tokens_signed_with_another_key_or_no_algorithm(browser: Browser) -> None:
    for forged in ("other-key", "none"):
        browser.cookies.clear()
        location = browser.start("corp").headers["location"]
        code, state = browser.oidc.authorize(location)
        nonce = browser.oidc.pending[code]["nonce"]
        if forged == "other-key":
            token = browser.oidc.id_token(nonce, key=_key())
        else:
            claims = {"iss": ISSUER, "aud": "nebulith", "sub": "u-123", "nonce": nonce}
            token = jwt.encode(
                claims | {"iat": int(time.time()), "exp": int(time.time()) + 60},
                key="",
                algorithm="none",
            )
        browser.oidc.overrides["id_token"] = token

        response = browser.get("/auth/oidc/corp/callback", params={"code": code, "state": state})

        assert response.status_code == 401, forged
        assert SESSION not in browser.cookies


def test_oidc_callbacks_are_bound_to_the_browser_and_used_once(browser: Browser) -> None:
    location = browser.start("corp").headers["location"]
    code, state = browser.oidc.authorize(location)
    stranger = Browser(browser.client, browser.oidc)

    wrong_browser = stranger.get("/auth/oidc/corp/callback", params={"code": code, "state": state})
    wrong_state = browser.get("/auth/oidc/corp/callback", params={"code": code, "state": "x"})
    replay = browser.get("/auth/oidc/corp/callback", params={"code": code, "state": state})

    assert wrong_browser.status_code == 401
    assert "expired or was already used" in wrong_browser.text
    assert wrong_state.status_code == 401
    assert "does not match this browser" in wrong_state.text
    assert replay.status_code == 401
    assert "expired or was already used" in replay.text


def test_oidc_errors_from_the_provider_are_shown(browser: Browser) -> None:
    browser.start("corp")

    response = browser.get(
        "/auth/oidc/corp/callback",
        params={"error": "access_denied", "error_description": "<b>No</b>"},
    )

    assert response.status_code == 401
    assert "&lt;b&gt;No&lt;/b&gt;" in response.text
    assert response.headers["content-security-policy"].startswith("default-src 'none'")


def test_sign_in_never_redirects_off_the_server() -> None:
    assert safe_next("/runs/abc") == "/runs/abc"
    for unsafe in ("https://evil.test", "//evil.test", "/\\evil.test", "", None, "runs"):
        assert safe_next(unsafe) == "/"


def test_an_existing_local_account_is_not_taken_over(
    settings: ServerSettings, browser: Browser
) -> None:
    _admin(settings, browser)
    browser.oidc.claims["preferred_username"] = "root"

    refused = browser.oidc_sign_in()
    linked = CliRunner().invoke(
        cli_app,
        ["users", "link", "root", "--provider", "corp", "--subject", "u-123", *_where(settings)],
    )
    browser.cookies.clear()
    accepted = browser.oidc_sign_in()

    assert refused.status_code == 401
    assert "already exists" in refused.text
    assert linked.exit_code == 0, linked.output
    assert accepted.status_code == 200
    assert browser.session()["user"]["username"] == "root"


def test_new_accounts_can_be_left_to_administrators(
    settings: ServerSettings, saml_keys: Saml
) -> None:
    for browser in _browser(settings, _config(saml_keys.path, allow_new_users=False)):
        response = browser.oidc_sign_in()

        assert response.status_code == 401
        assert "no account is linked" in response.text


def test_ldap_signs_in_through_the_directory(settings: ServerSettings, browser: Browser) -> None:
    def login(username: str, password: str) -> Any:
        return browser.post(
            "/auth/login",
            json={"username": username, "password": password, "provider": "directory"},
        )

    wrong = login("ada", "babbage")
    wildcard = login("*", "analytical-engine")
    right = login("Ada", "analytical-engine")
    user = browser.session()["user"]

    assert wrong.status_code == 401
    assert wrong.json()["detail"] == "invalid username or password"
    assert wildcard.status_code == 401
    assert right.status_code == 200, right.text
    assert user == {
        "username": "ada",
        "display_name": "Ada Lovelace",
        "role": "maintainer",
        "groups": ["everyone"],
        "source": "directory",
    }


def test_ldap_reports_a_refused_service_account(
    browser: Browser, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("TEST_LDAP_PASSWORD", "wrong")

    response = browser.post(
        "/auth/login",
        json={"username": "ada", "password": "analytical-engine", "provider": "directory"},
    )

    assert response.status_code == 401
    assert "service account" in response.json()["detail"]


def test_saml_signs_in_with_a_signed_assertion(browser: Browser, saml_keys: Saml) -> None:
    request_id = browser.saml_request_id()

    response = browser.post(
        "/auth/saml/campus/acs", data={"SAMLResponse": _response(saml_keys, request_id)}
    )

    assert response.status_code == 200, response.text
    assert browser.session()["user"] == {
        "username": "jdoe",
        "display_name": "Jane Doe",
        "role": "user",
        "groups": ["everyone"],
        "source": "campus",
    }


def test_saml_accepts_a_signed_response(browser: Browser, saml_keys: Saml) -> None:
    request_id = browser.saml_request_id()

    response = browser.post(
        "/auth/saml/campus/acs",
        data={"SAMLResponse": _response(saml_keys, request_id, sign="response")},
    )

    assert response.status_code == 200, response.text


def _replace_name_id(assertion: Any) -> None:
    name_id = assertion.find(f".//{{{ASSERTION}}}NameID")
    name_id.text = "admin@campus.test"


@pytest.mark.parametrize(
    ("variant", "message"),
    [
        ({"sign": "none"}, "signature"),
        ({"signer": "other"}, "signature"),
        ({"tamper": _replace_name_id}, "signature"),
        ({"audience": "https://other.test"}, "meant for another service"),
        ({"recipient": "https://other.test/acs"}, "not confirmed"),
        ({"in_response_to": "_forged"}, "not confirmed"),
        ({"not_after": "2001-01-01T00:00:00Z"}, "expired"),
        ({"issuer": "https://evil.test"}, "another identity provider"),
        ({"extra": f'<saml:Assertion xmlns:saml="{ASSERTION}" ID="_evil"/>'}, "exactly one"),
    ],
)
def test_saml_rejects_responses_that_do_not_fit(
    browser: Browser, saml_keys: Saml, variant: dict[str, Any], message: str
) -> None:
    request_id = browser.saml_request_id()
    if variant.get("signer") == "other":
        other = _key()
        variant["signer"] = Saml(other, _certificate(other), saml_keys.path)

    response = browser.post(
        "/auth/saml/campus/acs", data={"SAMLResponse": _response(saml_keys, request_id, **variant)}
    )

    assert response.status_code == 401
    assert message in response.text
    assert SESSION not in browser.cookies


def test_saml_refuses_document_types_and_unsolicited_responses(
    browser: Browser, saml_keys: Saml
) -> None:
    doctype = base64.b64encode(
        b'<?xml version="1.0"?><!DOCTYPE r [<!ENTITY x "y">]><r>&x;</r>'
    ).decode()
    unsolicited = browser.post(
        "/auth/saml/campus/acs", data={"SAMLResponse": _response(saml_keys, "_never")}
    )
    browser.saml_request_id()
    entity = browser.post("/auth/saml/campus/acs", data={"SAMLResponse": doctype})

    assert unsolicited.status_code == 401
    assert "expired or was already used" in unsolicited.text
    assert entity.status_code == 401
    assert "document type" in entity.text or "SAML response" in entity.text


def test_saml_metadata_describes_this_service(browser: Browser) -> None:
    response = browser.get("/auth/saml/campus/metadata")
    document = etree.fromstring(response.content)

    assert response.headers["content-type"].startswith("application/samlmetadata+xml")
    assert document.get("entityID") == SP_ENTITY
    assert ACS in response.text


def test_password_sign_in_can_be_turned_off(settings: ServerSettings, saml_keys: Saml) -> None:
    config = _config(saml_keys.path).model_copy(update={"password_login": False})
    for browser in _browser(settings, config):
        response = browser.post("/auth/login", json={"username": "root", "password": PASSWORD})

        assert response.status_code == 401
        assert browser.session()["password_login"] is False


def test_single_user_servers_have_no_sign_on(tmp_path: Path, saml_keys: Saml) -> None:
    settings = ServerSettings(token="t", data_dir=tmp_path / "s", runs_root=tmp_path / "r")
    for browser in _browser(settings, _config(saml_keys.path)):
        response = browser.get("/auth/sso/corp/start")

        assert response.status_code == 409
        assert "providers" not in browser.session() or browser.session()["providers"] == []


@pytest.mark.parametrize(
    ("change", "message"),
    [
        ({"issuer": "http://idp.test"}, "must use https"),
        ({"kind": "ldap", "url": "ldap://ldap.test", "user_base": "dc=test"}, "ldaps://"),
    ],
)
def test_insecure_providers_are_refused(change: dict[str, Any], message: str) -> None:
    provider = {"id": "x", "kind": "oidc", "label": "X", "issuer": ISSUER, "client_id": "c"}
    provider |= change
    if provider["kind"] == "ldap":
        provider = {
            key: value for key, value in provider.items() if key not in {"issuer", "client_id"}
        }

    with pytest.raises(ValidationError, match=message):
        AuthConfig.model_validate({"public_url": PUBLIC_URL, "providers": [provider]})


def test_redirecting_providers_need_the_public_address(tmp_path: Path) -> None:
    path = tmp_path / "auth.yaml"
    path.write_text(
        "providers:\n"
        "  - {id: corp, kind: oidc, label: C, issuer: https://idp.test, client_id: c}\n",
        encoding="utf-8",
    )

    with pytest.raises(ValidationError, match="public_url is required"):
        load_auth_config(path)


def test_relative_certificate_paths_are_read_beside_the_config(tmp_path: Path) -> None:
    path = tmp_path / "auth.yaml"
    path.write_text(
        f"public_url: {PUBLIC_URL}\nproviders:\n"
        "  - {id: campus, kind: saml, label: C, idp_entity_id: e, "
        "idp_sso_url: 'https://idp.test/sso', idp_certificate: certs/idp.pem}\n",
        encoding="utf-8",
    )

    provider = load_auth_config(path).providers[0]

    assert provider.kind == "saml"
    assert provider.idp_certificate == tmp_path / "certs" / "idp.pem"
