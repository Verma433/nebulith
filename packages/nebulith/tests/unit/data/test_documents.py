import json
import zipfile
from pathlib import Path

import pytest
from typer.testing import CliRunner

from nebulith.cli import app
from nebulith.data import DataError, document_rows, extract_text
from nebulith.data.documents import html_text, markdown_text

DOCX_BODY = (
    '<?xml version="1.0" encoding="UTF-8"?>'
    '<w:document xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main">'
    "<w:body><w:p><w:r><w:t>First paragraph</w:t></w:r></w:p>"
    "<w:p><w:r><w:t>Second</w:t><w:tab/><w:t>tabbed</w:t></w:r></w:p></w:body></w:document>"
)


def _pdf(text: str) -> bytes:
    stream = f"BT /F1 12 Tf 72 720 Td ({text}) Tj ET".encode()
    objects = [
        b"<< /Type /Catalog /Pages 2 0 R >>",
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>",
        b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents 4 0 R "
        b"/Resources << /Font << /F1 5 0 R >> >> >>",
        b"<< /Length " + str(len(stream)).encode() + b" >>\nstream\n" + stream + b"\nendstream",
        b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>",
    ]
    output = bytearray(b"%PDF-1.4\n")
    offsets = []
    for number, body in enumerate(objects, start=1):
        offsets.append(len(output))
        output += f"{number} 0 obj\n".encode() + body + b"\nendobj\n"
    xref = len(output)
    output += f"xref\n0 {len(objects) + 1}\n0000000000 65535 f \n".encode()
    output += b"".join(f"{offset:010d} 00000 n \n".encode() for offset in offsets)
    output += f"trailer\n<< /Size {len(objects) + 1} /Root 1 0 R >>\n".encode()
    output += f"startxref\n{xref}\n%%EOF\n".encode()
    return bytes(output)


def _docx(path: Path, body: str = DOCX_BODY) -> Path:
    with zipfile.ZipFile(path, "w") as archive:
        archive.writestr("word/document.xml", body)
    return path


def test_html_keeps_text_and_drops_scripts_and_styles(tmp_path: Path) -> None:
    markup = (
        "<html><head><title>t</title><style>p{}</style></head><body>"
        "<h1>Title</h1><p>One &amp; two</p><script>alert(1)</script><ul><li>item</li></ul>"
        "</body></html>"
    )
    page = tmp_path / "page.html"
    page.write_text(markup, encoding="utf-8")
    text = extract_text(page)

    assert text.splitlines() == ["Title", "", "One & two", "", "item"]
    assert "alert" not in html_text(markup)


def test_markdown_markup_is_removed_but_content_kept() -> None:
    markdown = (
        "# Heading\n\nSome **bold** and *italic* with a [link](http://x).\n\n```py\ncode()\n```\n"
    )
    text = markdown_text(markdown)

    assert "Heading" in text
    assert "Some bold and italic with a link." in text
    assert "code()" in text
    assert "```" not in text
    assert "http://x" not in text


def test_docx_paragraphs_and_tabs(tmp_path: Path) -> None:
    text = extract_text(_docx(tmp_path / "doc.docx"))
    assert text == "First paragraph\nSecond\ttabbed"


def test_pdf_text_is_extracted(tmp_path: Path) -> None:
    pdf = tmp_path / "paper.pdf"
    pdf.write_bytes(_pdf("Hello from a PDF"))
    assert extract_text(pdf) == "Hello from a PDF"


def test_unreadable_documents_raise_data_errors(tmp_path: Path) -> None:
    broken = tmp_path / "broken.docx"
    broken.write_bytes(b"not a zip")
    with pytest.raises(DataError, match="DOCX"):
        extract_text(broken)
    with pytest.raises(DataError, match="cannot be extracted"):
        extract_text(tmp_path / "data.bin")


def test_folders_yield_one_row_per_document(tmp_path: Path) -> None:
    (tmp_path / "nested").mkdir()
    (tmp_path / "nested" / "a.md").write_text("# A\n\nalpha", encoding="utf-8")
    (tmp_path / "b.txt").write_text("beta\n", encoding="utf-8")
    (tmp_path / "empty.txt").write_text("  \n", encoding="utf-8")
    (tmp_path / "ignored.csv").write_text("x,y\n", encoding="utf-8")

    rows = list(document_rows(tmp_path))

    assert rows == [
        {"text": "beta", "source": "b.txt"},
        {"text": "A\n\nalpha", "source": "nested/a.md"},
    ]


def test_cli_writes_a_jsonl_corpus(tmp_path: Path) -> None:
    source = tmp_path / "docs"
    source.mkdir()
    _docx(source / "report.docx")
    (source / "page.html").write_text("<p>Hello</p>", encoding="utf-8")
    corpus = tmp_path / "corpus.jsonl"

    result = CliRunner().invoke(app, ["data", "extract", str(source), "-o", str(corpus)])

    assert result.exit_code == 0, result.output
    records = [json.loads(line) for line in corpus.read_text("utf-8").splitlines()]
    assert [record["source"] for record in records] == ["page.html", "report.docx"]
    assert records[0]["text"] == "Hello"
