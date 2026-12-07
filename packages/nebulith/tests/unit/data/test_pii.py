import json
from pathlib import Path

import pytest
from typer.testing import CliRunner

from nebulith.cli.app import app
from nebulith.data.pii import count_pii, find_pii, redact_text, redact_value
from nebulith.spec.data import PiiKind

ALL = list(PiiKind)


@pytest.mark.parametrize(
    ("text", "kind"),
    [
        ("write to jane.doe+news@example.co.uk today", PiiKind.EMAIL),
        ("call +1 415-555-0132", PiiKind.PHONE),
        ("call (020) 7946 0958", PiiKind.PHONE),
        ("call 415.555.0132", PiiKind.PHONE),
        ("server 192.168.10.254 is down", PiiKind.IP_ADDRESS),
        ("card 4111 1111 1111 1111", PiiKind.CREDIT_CARD),
        ("card 5500-0000-0000-0004", PiiKind.CREDIT_CARD),
        ("iban GB82 WEST 1234 5698 7654 32", PiiKind.IBAN),
        ("iban DE89370400440532013000", PiiKind.IBAN),
        ("ssn 123-45-6789", PiiKind.US_SSN),
    ],
)
def test_personal_data_is_found(text: str, kind: PiiKind) -> None:
    assert [match.kind for match in find_pii(text, ALL)] == [kind]


@pytest.mark.parametrize(
    "text",
    [
        "released on 2024-01-15",
        "10 000 000 tokens",
        "python 3.12.1 and v1.2.3.4",
        "order 1234567890123",
        "card 4111 1111 1111 1112",
        "iban GB00 WEST 1234 5698 7654 32",
        "ssn 000-12-3456",
        "address 999.1.1.1",
        "user@localhost",
    ],
)
def test_lookalikes_are_not_flagged(text: str) -> None:
    assert find_pii(text, ALL) == []


def test_redaction_replaces_each_match_with_its_kind() -> None:
    text, counts = redact_text("mail a@b.io or c@d.io, ip 10.0.0.1", ALL, "[{kind}]")

    assert text == "mail [EMAIL] or [EMAIL], ip [IP_ADDRESS]"
    assert counts == {"email": 2, "ip_address": 1}


def test_only_the_chosen_kinds_are_redacted() -> None:
    text, _ = redact_text("a@b.io from 10.0.0.1", [PiiKind.IP_ADDRESS], "<{kind}>")

    assert text == "a@b.io from <IP_ADDRESS>"


def test_conversations_are_redacted_inside_messages() -> None:
    row = {
        "messages": [
            {"role": "user", "content": "I am at bob@corp.com"},
            {"role": "assistant", "content": "Noted."},
        ],
        "label": True,
    }

    redacted, counts = redact_value(row, ALL, "[{kind}]")

    assert redacted["messages"][0] == {"role": "user", "content": "I am at [EMAIL]"}
    assert redacted["messages"][1]["content"] == "Noted."
    assert redacted["label"] is True
    assert counts == {"email": 1}


def test_counting_reports_affected_rows() -> None:
    rows = [{"text": "a@b.io and c@d.io"}, {"text": "nothing"}, {"text": "ssn 123-45-6789"}]

    affected, totals = count_pii(rows, ALL)

    assert affected == 2
    assert totals == {"email": 2, "us_ssn": 1}


def test_the_command_counts_and_writes_a_redacted_copy(tmp_path: Path) -> None:
    source = tmp_path / "rows.jsonl"
    rows = [{"text": "mail a@b.io"}, {"text": "clean"}]
    source.write_text("\n".join(json.dumps(row) for row in rows), encoding="utf-8")
    output = tmp_path / "clean.jsonl"

    result = CliRunner().invoke(app, ["data", "pii", str(source), "--redact", str(output)])

    assert result.exit_code == 0, result.output
    assert "1 of 2 samples contain personal data" in result.output
    lines = [json.loads(line) for line in output.read_text(encoding="utf-8").splitlines()]
    assert lines == [{"text": "mail [EMAIL]"}, {"text": "clean"}]
