import asyncio
import importlib
import os
import ssl
from collections.abc import Callable
from typing import Any, cast

from nebulith.server.sso.config import LdapProvider
from nebulith.server.sso.identity import ExternalIdentity, SsoError, group_names

Connect = Callable[[LdapProvider, str | None, str | None], Any]
INVALID = "invalid username or password"


class BindRefusedError(RuntimeError):
    """The directory refused the credentials of a bind."""


class LdapClient:
    """Search-then-bind sign-in against an LDAP directory or Active Directory."""

    def __init__(self, provider: LdapProvider, *, connect: Connect | None = None) -> None:
        importlib.import_module("ldap3")
        self._provider = provider
        self._connect = connect or connect_ldap

    async def authenticate(self, username: str, password: str) -> ExternalIdentity:
        if not username or not password:
            raise SsoError(INVALID)
        return await asyncio.to_thread(self._authenticate, username, password)

    def _authenticate(self, username: str, password: str) -> ExternalIdentity:
        provider = self._provider
        ldap3: Any = importlib.import_module("ldap3")
        conv: Any = importlib.import_module("ldap3.utils.conv")
        service_password = os.environ.get(provider.bind_password_env or "")
        attributes = [provider.username_attribute, provider.display_name_attribute]
        attributes += [
            name for name in (provider.groups_attribute, provider.subject_attribute) if name
        ]
        try:
            try:
                directory = self._connect(provider, provider.bind_dn, service_password)
            except BindRefusedError as exc:
                raise SsoError("the directory refused Nebulith's service account") from exc
            try:
                directory.search(
                    provider.user_base,
                    provider.user_filter.format(username=conv.escape_filter_chars(username)),
                    search_scope=ldap3.SUBTREE,
                    attributes=attributes,
                    size_limit=2,
                )
                entries: list[Any] = list(directory.entries)
            finally:
                directory.unbind()
            if len(entries) != 1:
                raise SsoError(INVALID)
            entry = entries[0]
            try:
                self._connect(provider, str(entry.entry_dn), password).unbind()
            except BindRefusedError as exc:
                raise SsoError(INVALID) from exc
        except ldap3.core.exceptions.LDAPException as exc:
            raise SsoError(f"the directory could not be reached: {exc}") from exc
        values: dict[str, Any] = entry.entry_attributes_as_dict
        subject_attribute = provider.subject_attribute or provider.username_attribute
        return ExternalIdentity(
            provider=provider.id,
            subject=_first(values, subject_attribute) or str(entry.entry_dn).casefold(),
            username=_first(values, provider.username_attribute) or username,
            display_name=_first(values, provider.display_name_attribute),
            groups=group_names(_all(values, provider.groups_attribute)),
        )


def connect_ldap(provider: LdapProvider, user: str | None, password: str | None) -> Any:
    ldap3: Any = importlib.import_module("ldap3")
    tls = ldap3.Tls(
        validate=ssl.CERT_REQUIRED,
        ca_certs_file=str(provider.ca_file) if provider.ca_file else None,
    )
    server = ldap3.Server(
        provider.url,
        use_ssl=provider.url.startswith("ldaps://"),
        tls=tls,
        connect_timeout=provider.timeout_seconds,
        get_info=ldap3.NONE,
    )
    connection = ldap3.Connection(
        server,
        user=user,
        password=password,
        receive_timeout=provider.timeout_seconds,
        read_only=True,
    )
    connection.open()
    if provider.start_tls and not connection.start_tls():
        raise ldap3.core.exceptions.LDAPStartTLSError("the directory refused StartTLS")
    if not connection.bind():
        connection.unbind()
        raise BindRefusedError(user or "anonymous")
    return connection


def _first(values: dict[str, Any], name: str | None) -> str:
    items = _all(values, name)
    return items[0] if items else ""


def _all(values: dict[str, Any], name: str | None) -> list[str]:
    if not name:
        return []
    match = next((key for key in values if key.casefold() == name.casefold()), None)
    raw: object = values.get(match, []) if match else []
    items = cast(list[object], raw) if isinstance(raw, list) else [raw]
    return [_text(item) for item in items if item]


def _text(value: Any) -> str:
    if isinstance(value, bytes):
        try:
            return value.decode()
        except UnicodeDecodeError:
            return value.hex()
    return str(value)
