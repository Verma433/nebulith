from pathlib import Path
from typing import Annotated, Any, Literal
from urllib.parse import urlsplit

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    ValidationInfo,
    field_validator,
    model_validator,
)
from ruamel.yaml import YAML

from nebulith.server.access import Role

PROVIDER_ID_PATTERN = r"^[a-z0-9][a-z0-9-]{0,31}$"
LOCAL_HOSTS = {"localhost", "127.0.0.1", "::1"}


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class Mapping(_Strict):
    """How a provider's groups become Nebulith roles and group memberships."""

    roles: dict[str, Role] = Field(
        default_factory=dict[str, Role],
        description="Provider group to instance role; the highest matching role applies.",
    )
    default_role: Role = Role.USER
    groups: dict[str, str] = Field(
        default_factory=dict[str, str],
        description="Provider group to Nebulith group; membership of these groups is kept in sync.",
    )
    allow_new_users: bool = Field(
        default=True, description="Create an account on the first sign-in."
    )

    @field_validator("roles", "groups")
    @classmethod
    def _casefold_keys(cls, value: dict[str, Any]) -> dict[str, Any]:
        return {key.casefold(): item for key, item in value.items()}


class _Provider(_Strict):
    id: str = Field(pattern=PROVIDER_ID_PATTERN)
    label: str = Field(min_length=1, max_length=64)
    mapping: Mapping = Field(default_factory=Mapping)


class OidcProvider(_Provider):
    kind: Literal["oidc"]
    issuer: str
    client_id: str = Field(min_length=1)
    client_secret_env: str | None = Field(
        default=None, description="Environment variable holding the client secret."
    )
    scopes: list[str] = Field(default_factory=lambda: ["openid", "profile", "email"])
    username_claim: str = "preferred_username"
    display_name_claim: str = "name"
    groups_claim: str | None = "groups"

    @field_validator("issuer")
    @classmethod
    def _secure_issuer(cls, value: str) -> str:
        return _require_https(value.rstrip("/"), "issuer")

    @field_validator("scopes")
    @classmethod
    def _openid_scope(cls, value: list[str]) -> list[str]:
        return value if "openid" in value else ["openid", *value]


class LdapProvider(_Provider):
    kind: Literal["ldap"]
    url: str = Field(pattern=r"^ldaps?://")
    bind_dn: str | None = None
    bind_password_env: str | None = None
    user_base: str
    user_filter: str = Field(default="(uid={username})", pattern=r"\{username\}")
    username_attribute: str = "uid"
    display_name_attribute: str = "cn"
    groups_attribute: str | None = "memberOf"
    subject_attribute: str | None = Field(
        default=None, description="Stable identifier; defaults to the username attribute."
    )
    start_tls: bool = False
    ca_file: Path | None = None
    timeout_seconds: float = Field(default=10, gt=0, le=120)

    @field_validator("ca_file")
    @classmethod
    def _ca_beside_config(cls, value: Path | None, info: ValidationInfo) -> Path | None:
        return None if value is None else _beside_config(value, info)

    @model_validator(mode="after")
    def _encrypted(self) -> "LdapProvider":
        if self.url.startswith("ldap://") and not self.start_tls:
            host = urlsplit(self.url).hostname or ""
            if host not in LOCAL_HOSTS:
                raise ValueError("use ldaps:// or start_tls, so passwords are not sent in clear")
        return self


class SamlProvider(_Provider):
    kind: Literal["saml"]
    idp_entity_id: str = Field(min_length=1)
    idp_sso_url: str
    idp_certificate: Path = Field(description="PEM certificate the identity provider signs with.")
    sp_entity_id: str | None = Field(
        default=None, description="This server's entity ID; defaults to its metadata URL."
    )
    username_attribute: str | None = Field(
        default=None, description="Attribute holding the username; the NameID when empty."
    )
    display_name_attribute: str | None = "displayName"
    groups_attribute: str | None = None
    clock_skew_seconds: int = Field(default=120, ge=0, le=600)

    @field_validator("idp_sso_url")
    @classmethod
    def _secure_sso_url(cls, value: str) -> str:
        return _require_https(value, "idp_sso_url")

    @field_validator("idp_certificate")
    @classmethod
    def _certificate_beside_config(cls, value: Path, info: ValidationInfo) -> Path:
        return _beside_config(value, info)


Provider = Annotated[OidcProvider | LdapProvider | SamlProvider, Field(discriminator="kind")]


class AuthConfig(_Strict):
    public_url: str | None = Field(
        default=None, description="Address users open, such as https://nebulith.example.org."
    )
    password_login: bool = Field(default=True, description="Allow signing in with local accounts.")
    providers: list[Provider] = Field(default_factory=list[Provider])

    @field_validator("public_url")
    @classmethod
    def _secure_public_url(cls, value: str | None) -> str | None:
        return None if value is None else _require_https(value.rstrip("/"), "public_url")

    @model_validator(mode="after")
    def _consistent(self) -> "AuthConfig":
        ids = [provider.id for provider in self.providers]
        if duplicates := sorted({item for item in ids if ids.count(item) > 1}):
            raise ValueError(f"duplicate provider ids: {', '.join(duplicates)}")
        redirects = [p.id for p in self.providers if not isinstance(p, LdapProvider)]
        if redirects and self.public_url is None:
            raise ValueError(f"public_url is required for {', '.join(redirects)}")
        if not self.password_login and not self.providers:
            raise ValueError("password_login is off and no provider is configured")
        return self

    def provider(self, provider_id: str) -> OidcProvider | LdapProvider | SamlProvider | None:
        return next((item for item in self.providers if item.id == provider_id), None)


def load_auth_config(path: Path) -> AuthConfig:
    yaml = YAML(typ="safe")
    with path.open(encoding="utf-8") as handle:
        data: object = yaml.load(handle)  # pyright: ignore[reportUnknownMemberType]
    return AuthConfig.model_validate(data or {}, context={"base": path.parent})


def _beside_config(value: Path, info: ValidationInfo) -> Path:
    context: dict[str, Any] = info.context or {}
    base = context.get("base")
    return base / value if isinstance(base, Path) and not value.is_absolute() else value


def _require_https(value: str, field: str) -> str:
    parts = urlsplit(value)
    if parts.scheme == "https" or (parts.scheme == "http" and parts.hostname in LOCAL_HOSTS):
        return value
    raise ValueError(f"{field} must use https")
