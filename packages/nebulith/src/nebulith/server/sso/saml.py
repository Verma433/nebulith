import base64
import binascii
import importlib
import time
import zlib
from collections.abc import Callable
from datetime import UTC, datetime
from typing import Any
from urllib.parse import urlencode
from xml.sax.saxutils import escape, quoteattr

from nebulith.server.sso.config import SamlProvider
from nebulith.server.sso.identity import ExternalIdentity, SsoError, group_names

PROTOCOL = "urn:oasis:names:tc:SAML:2.0:protocol"
ASSERTION = "urn:oasis:names:tc:SAML:2.0:assertion"
METADATA = "urn:oasis:names:tc:SAML:2.0:metadata"
POST_BINDING = "urn:oasis:names:tc:SAML:2.0:bindings:HTTP-POST"
REDIRECT_BINDING = "urn:oasis:names:tc:SAML:2.0:bindings:HTTP-Redirect"
SUCCESS = "urn:oasis:names:tc:SAML:2.0:status:Success"
BEARER = "urn:oasis:names:tc:SAML:2.0:cm:bearer"
MAX_RESPONSE_BYTES = 256 * 1024
ACCEPTED_SIGNATURES = (
    "RSA_SHA256",
    "RSA_SHA384",
    "RSA_SHA512",
    "SHA256_RSA_MGF1",
    "SHA384_RSA_MGF1",
    "SHA512_RSA_MGF1",
    "ECDSA_SHA256",
    "ECDSA_SHA384",
    "ECDSA_SHA512",
)


class SamlClient:
    """A SAML 2.0 service provider: redirect binding out, signed POST binding back."""

    def __init__(
        self,
        provider: SamlProvider,
        *,
        acs_url: str,
        metadata_url: str,
        clock: Callable[[], float] = time.time,
    ) -> None:
        self._provider = provider
        self.acs_url = acs_url
        self.entity_id = provider.sp_entity_id or metadata_url
        self._clock = clock
        try:
            self._certificate = provider.idp_certificate.read_text(encoding="ascii")
        except OSError as exc:
            raise SsoError(f"the certificate of {provider.id} cannot be read: {exc}") from exc

    def begin(self, request_id: str, relay_state: str) -> str:
        instant = _instant(self._clock())
        request = (
            f'<samlp:AuthnRequest xmlns:samlp="{PROTOCOL}" xmlns:saml="{ASSERTION}" '
            f'ID={quoteattr(request_id)} Version="2.0" IssueInstant="{instant}" '
            f"Destination={quoteattr(self._provider.idp_sso_url)} "
            f"AssertionConsumerServiceURL={quoteattr(self.acs_url)} "
            f'ProtocolBinding="{POST_BINDING}">'
            f"<saml:Issuer>{escape(self.entity_id)}</saml:Issuer>"
            '<samlp:NameIDPolicy AllowCreate="true"/>'
            "</samlp:AuthnRequest>"
        )
        compressor = zlib.compressobj(wbits=-15)
        deflated = compressor.compress(request.encode()) + compressor.flush()
        query = urlencode(
            {
                "SAMLRequest": base64.b64encode(deflated).decode("ascii"),
                "RelayState": relay_state,
            }
        )
        separator = "&" if "?" in self._provider.idp_sso_url else "?"
        return f"{self._provider.idp_sso_url}{separator}{query}"

    def metadata(self) -> str:
        return (
            '<?xml version="1.0" encoding="UTF-8"?>'
            f'<md:EntityDescriptor xmlns:md="{METADATA}" entityID={quoteattr(self.entity_id)}>'
            '<md:SPSSODescriptor AuthnRequestsSigned="false" WantAssertionsSigned="true" '
            f'protocolSupportEnumeration="{PROTOCOL}">'
            f'<md:AssertionConsumerService Binding="{POST_BINDING}" '
            f'Location={quoteattr(self.acs_url)} index="0" isDefault="true"/>'
            "</md:SPSSODescriptor></md:EntityDescriptor>"
        )

    def complete(self, encoded: str, request_id: str) -> ExternalIdentity:
        raw = _decode(encoded)
        root = _parse(raw)
        if root.tag != f"{{{PROTOCOL}}}Response":
            raise SsoError("the identity provider did not send a SAML response")
        if root.findall(f".//{{{ASSERTION}}}EncryptedAssertion"):
            raise SsoError("encrypted assertions are not supported; turn off encryption at the IdP")
        if len(root.findall(f".//{{{ASSERTION}}}Assertion")) != 1:
            raise SsoError("the SAML response must hold exactly one assertion")
        status = root.find(f"{{{PROTOCOL}}}Status/{{{PROTOCOL}}}StatusCode")
        if status is None or status.get("Value") != SUCCESS:
            raise SsoError("the identity provider did not authenticate the user")
        signed = self._verified(raw)
        if signed.tag == f"{{{PROTOCOL}}}Response":
            self._check_response(signed, request_id)
            assertions = signed.findall(f"{{{ASSERTION}}}Assertion")
            if len(assertions) != 1:
                raise SsoError("the signed response must hold exactly one assertion")
            assertion = assertions[0]
        elif signed.tag == f"{{{ASSERTION}}}Assertion":
            self._check_response(root, request_id)
            assertion = signed
        else:
            raise SsoError("the signature covers neither the response nor the assertion")
        return self._identity(assertion, request_id)

    def _verified(self, raw: bytes) -> Any:
        signxml: Any = importlib.import_module("signxml")
        methods = frozenset(
            getattr(signxml.SignatureMethod, name)
            for name in ACCEPTED_SIGNATURES
            if hasattr(signxml.SignatureMethod, name)
        )
        config = signxml.SignatureConfiguration(expect_references=1, signature_methods=methods)
        try:
            result: Any = signxml.XMLVerifier().verify(
                raw, x509_cert=self._certificate, expect_config=config, parser=_parser()
            )
        except (signxml.exceptions.InvalidInput, signxml.exceptions.InvalidSignature) as exc:
            raise SsoError(f"the SAML signature is not valid: {exc}") from exc
        if result.signed_xml is None:
            raise SsoError("the SAML signature covers no element")
        return result.signed_xml

    def _check_response(self, response: Any, request_id: str) -> None:
        destination = response.get("Destination")
        if destination is not None and destination != self.acs_url:
            raise SsoError("the SAML response was sent to another address")
        if response.get("InResponseTo") != request_id:
            raise SsoError("the SAML response does not belong to this sign-in")
        issuer = response.find(f"{{{ASSERTION}}}Issuer")
        if issuer is not None and (issuer.text or "").strip() != self._provider.idp_entity_id:
            raise SsoError("the SAML response comes from another identity provider")

    def _identity(self, assertion: Any, request_id: str) -> ExternalIdentity:
        now = self._clock()
        skew = self._provider.clock_skew_seconds
        issuer = assertion.find(f"{{{ASSERTION}}}Issuer")
        if issuer is None or (issuer.text or "").strip() != self._provider.idp_entity_id:
            raise SsoError("the assertion comes from another identity provider")
        conditions = assertion.find(f"{{{ASSERTION}}}Conditions")
        if conditions is None:
            raise SsoError("the assertion has no conditions")
        if _time(conditions.get("NotBefore"), default=now) > now + skew:
            raise SsoError("the assertion is not valid yet; check the clocks")
        if _time(conditions.get("NotOnOrAfter"), default=0) <= now - skew:
            raise SsoError("the assertion has expired")
        audiences = {
            (item.text or "").strip()
            for item in conditions.findall(
                f"{{{ASSERTION}}}AudienceRestriction/{{{ASSERTION}}}Audience"
            )
        }
        if self.entity_id not in audiences:
            raise SsoError("the assertion is meant for another service")
        subject = assertion.find(f"{{{ASSERTION}}}Subject")
        name_id = None if subject is None else subject.find(f"{{{ASSERTION}}}NameID")
        if name_id is None or not (name_id.text or "").strip():
            raise SsoError("the assertion names no subject")
        self._check_confirmation(subject, request_id, now, skew)
        attributes = _attributes(assertion)
        subject_id = name_id.text.strip()
        username_attribute = self._provider.username_attribute
        username = _first(attributes, username_attribute) if username_attribute else subject_id
        if not username:
            raise SsoError(f"the assertion has no {username_attribute} attribute")
        return ExternalIdentity(
            provider=self._provider.id,
            subject=subject_id,
            username=username,
            display_name=_first(attributes, self._provider.display_name_attribute),
            groups=group_names(attributes.get(self._provider.groups_attribute or "", [])),
        )

    def _check_confirmation(self, subject: Any, request_id: str, now: float, skew: int) -> None:
        for confirmation in subject.findall(f"{{{ASSERTION}}}SubjectConfirmation"):
            if confirmation.get("Method") != BEARER:
                continue
            data = confirmation.find(f"{{{ASSERTION}}}SubjectConfirmationData")
            if data is None:
                continue
            if (
                data.get("Recipient") == self.acs_url
                and data.get("InResponseTo") == request_id
                and _time(data.get("NotOnOrAfter"), default=0) > now - skew
            ):
                return
        raise SsoError("the assertion is not confirmed for this sign-in")


def _decode(encoded: str) -> bytes:
    compact = "".join(encoded.split())
    if len(compact) > MAX_RESPONSE_BYTES * 4 // 3 + 4:
        raise SsoError("the SAML response is too large")
    try:
        return base64.b64decode(compact, validate=True)
    except (binascii.Error, ValueError) as exc:
        raise SsoError("the SAML response is not valid base64") from exc


def _parser() -> Any:
    etree: Any = importlib.import_module("lxml.etree")
    return etree.XMLParser(resolve_entities=False, no_network=True, huge_tree=False, load_dtd=False)


def _parse(raw: bytes) -> Any:
    etree: Any = importlib.import_module("lxml.etree")
    try:
        document: Any = etree.fromstring(raw, parser=_parser()).getroottree()
    except etree.XMLSyntaxError as exc:
        raise SsoError("the SAML response is not well-formed XML") from exc
    if document.docinfo.doctype:
        raise SsoError("the SAML response must not declare a document type")
    return document.getroot()


def _attributes(assertion: Any) -> dict[str, list[str]]:
    found: dict[str, list[str]] = {}
    for attribute in assertion.findall(
        f"{{{ASSERTION}}}AttributeStatement/{{{ASSERTION}}}Attribute"
    ):
        values = [
            (value.text or "").strip()
            for value in attribute.findall(f"{{{ASSERTION}}}AttributeValue")
        ]
        for key in (attribute.get("Name"), attribute.get("FriendlyName")):
            if key:
                found.setdefault(key, []).extend(item for item in values if item)
    return found


def _first(attributes: dict[str, list[str]], name: str | None) -> str:
    values = attributes.get(name or "", [])
    return values[0] if values else ""


def _time(value: str | None, *, default: float) -> float:
    if not value:
        return default
    try:
        moment = datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError as exc:
        raise SsoError(f"the assertion has an invalid time {value}") from exc
    return (moment if moment.tzinfo else moment.replace(tzinfo=UTC)).timestamp()


def _instant(seconds: float) -> str:
    return datetime.fromtimestamp(seconds, UTC).strftime("%Y-%m-%dT%H:%M:%SZ")
