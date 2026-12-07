import asyncio
from datetime import UTC, datetime, timedelta
from email.message import EmailMessage
from typing import Any

import pytest

from nebulith.events import RunStatus
from nebulith.server.notifications import Notifier, SmtpSettings
from nebulith.server.schemas import RunOut
from nebulith.spec import dumps_spec, parse_spec

STARTED = datetime(2026, 12, 7, 9, 0, tzinfo=UTC)


def _run(status: RunStatus, **fields: Any) -> RunOut:
    values: dict[str, Any] = {
        "id": "r1",
        "name": "support-bot",
        "target": "local",
        "status": status,
        "created_at": STARTED,
        "started_at": STARTED,
        "finished_at": STARTED + timedelta(minutes=90),
        "last_seq": 9,
        "step": 300,
        "max_steps": 300,
        "error": None,
        "directory": None,
    }
    return RunOut.model_validate(values | fields)


def _spec(spec_data: dict[str, Any], **notifications: Any) -> str:
    return dumps_spec(parse_spec(spec_data | {"notifications": notifications}))


SMTP = SmtpSettings(host="smtp.example.org", sender="nebulith@example.org")


def test_settings_come_from_the_environment() -> None:
    settings = SmtpSettings.from_env(
        {
            "NEBULITH_SMTP_HOST": "smtp.example.org",
            "NEBULITH_SMTP_SECURITY": "tls",
            "NEBULITH_SMTP_USERNAME": "bot",
            "NEBULITH_SMTP_PASSWORD": "pw",
            "NEBULITH_SMTP_ALLOWED_DOMAINS": "example.org, lab.example.net",
            "NEBULITH_SMTP_PUBLIC_URL": "https://nebulith.example.org/",
        }
    )

    assert settings is not None
    assert (settings.port, settings.sender) == (465, "nebulith@smtp.example.org")
    assert settings.allowed_domains == ("example.org", "lab.example.net")
    assert settings.public_url == "https://nebulith.example.org"
    assert "pw" not in repr(settings)
    assert SmtpSettings.from_env({}) is None


def test_unencrypted_smtp_is_only_for_a_local_relay() -> None:
    assert SmtpSettings(host="localhost", sender="a@b.io", security="none").port == 587
    with pytest.raises(ValueError, match="unencrypted"):
        SmtpSettings(host="smtp.example.org", sender="a@b.io", security="none")
    with pytest.raises(ValueError, match="SECURITY"):
        SmtpSettings.from_env({"NEBULITH_SMTP_HOST": "h", "NEBULITH_SMTP_SECURITY": "ssl"})


def test_allowed_domains_include_subdomains() -> None:
    settings = SmtpSettings(host="h", sender="a@b.io", allowed_domains=("example.org",))

    assert settings.allows("ana@example.org")
    assert settings.allows("ana@lab.example.org")
    assert not settings.allows("ana@example.org.evil.io")


def test_a_finished_run_e_mails_its_recipients(spec_data: dict[str, Any]) -> None:
    spec = _spec(spec_data, email=["ana@example.org"])

    message = Notifier(SMTP).message(_run(RunStatus.SUCCEEDED), spec)

    assert message is not None
    assert message["To"] == "ana@example.org"
    assert message["Subject"] == "Nebulith: run support-bot succeeded"
    body = message.get_content()
    assert "Reached step 300 of 300." in body
    assert "Ran for 90.0 minutes." in body


def test_only_the_chosen_outcomes_notify(spec_data: dict[str, Any]) -> None:
    notifier = Notifier(SMTP)
    spec = _spec(spec_data, email=["ana@example.org"])

    failed = notifier.message(_run(RunStatus.FAILED, error="CUDA out of memory"), spec)

    assert notifier.message(_run(RunStatus.CANCELLED), spec) is None
    assert notifier.message(_run(RunStatus.RUNNING), spec) is None
    assert failed is not None
    assert "Error: CUDA out of memory" in failed.get_content()


def test_no_smtp_or_no_recipients_send_nothing(spec_data: dict[str, Any]) -> None:
    run = _run(RunStatus.SUCCEEDED)
    restricted = SmtpSettings(host="h", sender="a@b.io", allowed_domains=("example.org",))

    assert Notifier(None).message(run, _spec(spec_data, email=["ana@example.org"])) is None
    assert Notifier(SMTP).message(run, _spec(spec_data)) is None
    assert Notifier(restricted).message(run, _spec(spec_data, email=["x@other.io"])) is None


def test_send_failures_are_logged_not_raised(
    spec_data: dict[str, Any], caplog: pytest.LogCaptureFixture
) -> None:
    def refuse(_settings: SmtpSettings, _message: EmailMessage) -> None:
        raise ConnectionRefusedError("no route")

    notifier = Notifier(SMTP, send=refuse)

    spec = _spec(spec_data, email=["a@example.org"])
    asyncio.run(notifier.run_ended(_run(RunStatus.SUCCEEDED), spec))

    assert "no route" in caplog.text


def test_invalid_addresses_are_refused_by_the_spec(spec_data: dict[str, Any]) -> None:
    with pytest.raises(ValueError, match="notifications"):
        parse_spec(spec_data | {"notifications": {"email": ["not an address"]}})
