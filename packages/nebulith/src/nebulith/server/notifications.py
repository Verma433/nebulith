import asyncio
import ipaddress
import logging
import smtplib
import ssl
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from email.message import EmailMessage
from typing import Literal

from nebulith.events import RunStatus
from nebulith.server.schemas import RunOut
from nebulith.server.specs import SpecRejectedError, accepted_job
from nebulith.spec.notifications import NotifyOn

logger = logging.getLogger(__name__)

SMTP_ENV = "NEBULITH_SMTP_"
SMTP_TIMEOUT_SECONDS = 30
SmtpSecurity = Literal["starttls", "tls", "none"]
_SECURITY: tuple[SmtpSecurity, ...] = ("starttls", "tls", "none")
_OUTCOMES = {
    RunStatus.SUCCEEDED: NotifyOn.SUCCEEDED,
    RunStatus.FAILED: NotifyOn.FAILED,
    RunStatus.CANCELLED: NotifyOn.CANCELLED,
}


@dataclass(frozen=True, slots=True)
class SmtpSettings:
    host: str
    sender: str
    port: int = 587
    security: SmtpSecurity = "starttls"
    username: str | None = None
    password: str | None = field(default=None, repr=False)
    allowed_domains: tuple[str, ...] = ()
    public_url: str | None = None

    def __post_init__(self) -> None:
        if self.security == "none" and not _loopback(self.host):
            raise ValueError("unencrypted SMTP is only allowed to a relay on this machine")
        if self.password and self.security == "none":
            raise ValueError("an SMTP password needs starttls or tls")

    @classmethod
    def from_env(cls, environ: Mapping[str, str]) -> "SmtpSettings | None":
        """NEBULITH_SMTP_HOST, _PORT, _SECURITY, _USERNAME, _PASSWORD, _FROM, _ALLOWED_DOMAINS."""

        def value(name: str) -> str | None:
            return environ.get(SMTP_ENV + name) or None

        host = value("HOST")
        if host is None:
            return None
        security = value("SECURITY") or "starttls"
        if security not in _SECURITY:
            raise ValueError(f"{SMTP_ENV}SECURITY must be one of {', '.join(_SECURITY)}")
        default_port = {"starttls": 587, "tls": 465, "none": 25}[security]
        domains = (value("ALLOWED_DOMAINS") or "").split(",")
        return cls(
            host=host,
            sender=value("FROM") or f"nebulith@{host}",
            port=int(value("PORT") or default_port),
            security=security,  # pyright: ignore[reportArgumentType]
            username=value("USERNAME"),
            password=value("PASSWORD"),
            allowed_domains=tuple(domain.strip().lower() for domain in domains if domain.strip()),
            public_url=(value("PUBLIC_URL") or "").rstrip("/") or None,
        )

    def allows(self, address: str) -> bool:
        if not self.allowed_domains:
            return True
        domain = address.rsplit("@", 1)[-1].lower()
        return any(
            domain == allowed or domain.endswith(f".{allowed}") for allowed in self.allowed_domains
        )


Sender = Callable[[SmtpSettings, EmailMessage], None]


class Notifier:
    """E-mails the addresses in a run's spec when it ends (MON-7, ADR-0024)."""

    def __init__(self, smtp: SmtpSettings | None, *, send: Sender | None = None) -> None:
        self._smtp = smtp
        self._send = send or send_smtp

    @property
    def enabled(self) -> bool:
        return self._smtp is not None

    async def run_ended(self, run: RunOut, spec: str) -> None:
        message = self.message(run, spec)
        if message is None or self._smtp is None:
            return
        try:
            await asyncio.to_thread(self._send, self._smtp, message)
        except (OSError, smtplib.SMTPException) as exc:
            logger.warning("e-mailing about run %s failed: %s", run.id, exc)

    def message(self, run: RunOut, spec: str) -> EmailMessage | None:
        smtp = self._smtp
        outcome = _OUTCOMES.get(run.status)
        if smtp is None or outcome is None:
            return None
        try:
            settings = accepted_job(spec).notifications
        except SpecRejectedError:
            return None
        recipients = [address for address in settings.email if smtp.allows(address)]
        if outcome not in settings.on or not recipients:
            return None
        message = EmailMessage()
        message["From"] = smtp.sender
        message["To"] = ", ".join(recipients)
        message["Subject"] = f"Nebulith: run {run.name} {run.status.value}"
        message.set_content(_body(run, smtp.public_url))
        return message


def send_smtp(settings: SmtpSettings, message: EmailMessage) -> None:
    context = ssl.create_default_context()
    if settings.security == "tls":
        client: smtplib.SMTP = smtplib.SMTP_SSL(
            settings.host, settings.port, timeout=SMTP_TIMEOUT_SECONDS, context=context
        )
    else:
        client = smtplib.SMTP(settings.host, settings.port, timeout=SMTP_TIMEOUT_SECONDS)
    with client:
        if settings.security == "starttls":
            client.starttls(context=context)
        if settings.username and settings.password:
            client.login(settings.username, settings.password)
        client.send_message(message)


def _body(run: RunOut, public_url: str | None) -> str:
    lines = [f"Run {run.name} ({run.id}) {run.status.value} on target {run.target}."]
    if run.step is not None:
        total = f" of {run.max_steps}" if run.max_steps else ""
        lines.append(f"Reached step {run.step}{total}.")
    if run.started_at and run.finished_at:
        minutes = (run.finished_at - run.started_at).total_seconds() / 60
        lines.append(f"Ran for {minutes:.1f} minutes.")
    if run.error:
        lines += ["", f"Error: {run.error}"]
    if public_url:
        lines += ["", f"{public_url}/runs/{run.id}"]
    return "\n".join(lines) + "\n"


def _loopback(host: str) -> bool:
    if host == "localhost":
        return True
    try:
        return ipaddress.ip_address(host).is_loopback
    except ValueError:
        return False
