import re
import zipfile
from collections.abc import Iterator
from html.parser import HTMLParser
from pathlib import Path
from xml.etree import ElementTree

from nebulith.data.errors import DataError

DOCUMENT_SUFFIXES = (".pdf", ".docx", ".html", ".htm", ".md", ".markdown", ".txt")
MAX_DOCX_XML_BYTES = 256 * 1024 * 1024
_WORD = "{http://schemas.openxmlformats.org/wordprocessingml/2006/main}"
_BLOCK_TAGS = frozenset(
    {
        "p",
        "div",
        "br",
        "li",
        "tr",
        "h1",
        "h2",
        "h3",
        "h4",
        "h5",
        "h6",
        "pre",
        "blockquote",
        "section",
        "article",
        "header",
        "footer",
        "table",
        "ul",
        "ol",
        "hr",
    }
)
_SKIPPED_TAGS = frozenset({"script", "style", "noscript", "template", "svg", "head"})
_MARKDOWN_RULES: tuple[tuple[re.Pattern[str], str], ...] = (
    (re.compile(r"^```.*$|^~~~.*$", re.MULTILINE), ""),
    (re.compile(r"!\[([^\]]*)\]\([^)]*\)"), r"\1"),
    (re.compile(r"\[([^\]]+)\]\([^)]*\)"), r"\1"),
    (re.compile(r"^\s{0,3}#{1,6}\s+", re.MULTILINE), ""),
    (re.compile(r"^\s{0,3}>\s?", re.MULTILINE), ""),
    (re.compile(r"(\*\*|__)(.+?)\1"), r"\2"),
    (re.compile(r"(?<![\w*])([*_])(?!\s)(.+?)(?<!\s)\1(?![\w*])"), r"\2"),
    (re.compile(r"`([^`]+)`"), r"\1"),
    (re.compile(r"<[^>\n]+>"), ""),
    (re.compile(r"^\s{0,3}([-*_]\s*){3,}$", re.MULTILINE), ""),
)
_BLANK_RUNS = re.compile(r"\n{3,}")


def document_files(path: Path) -> list[Path]:
    """The documents at a path: the file itself, or every supported file under a folder."""
    if path.is_file():
        return [path]
    if path.is_dir():
        return sorted(
            item
            for item in path.rglob("*")
            if item.is_file() and item.suffix.lower() in DOCUMENT_SUFFIXES
        )
    raise DataError(f"{path} does not exist")


def document_rows(path: Path) -> Iterator[dict[str, str]]:
    """One row per document with its text; documents without text are skipped."""
    root = path if path.is_dir() else path.parent
    for file in document_files(path):
        text = extract_text(file)
        if text:
            yield {"text": text, "source": file.relative_to(root).as_posix()}


def extract_text(path: Path) -> str:
    match path.suffix.lower():
        case ".pdf":
            text = _pdf(path)
        case ".docx":
            text = _docx(path)
        case ".html" | ".htm":
            text = html_text(_read(path))
        case ".md" | ".markdown":
            text = markdown_text(_read(path))
        case ".txt":
            text = _read(path)
        case suffix:
            raise DataError(f"{path}: {suffix or 'files without a suffix'} cannot be extracted")
    return _tidy(text)


def html_text(markup: str) -> str:
    parser = _TextParser()
    parser.feed(markup)
    parser.close()
    return "".join(parser.parts)


def markdown_text(markdown: str) -> str:
    for pattern, replacement in _MARKDOWN_RULES:
        markdown = pattern.sub(replacement, markdown)
    return markdown


def _pdf(path: Path) -> str:
    try:
        from pypdf import PdfReader  # noqa: PLC0415 - optional dependency
        from pypdf.errors import PdfReadError  # noqa: PLC0415
    except ImportError as exc:
        raise DataError(
            "reading PDF files needs pypdf; install nebulith[documents] or nebulith[engine]"
        ) from exc
    try:
        reader = PdfReader(path)
        if reader.is_encrypted and not reader.decrypt(""):
            raise DataError(f"{path}: the PDF is password-protected")
        return "\n\n".join(page.extract_text() or "" for page in reader.pages)
    except (PdfReadError, OSError, ValueError) as exc:
        raise DataError(f"{path}: unreadable PDF ({exc})") from exc


def _docx(path: Path) -> str:
    try:
        with zipfile.ZipFile(path) as archive:
            info = archive.getinfo("word/document.xml")
            if info.file_size > MAX_DOCX_XML_BYTES:
                raise DataError(f"{path}: the document body is too large")
            root = ElementTree.fromstring(archive.read(info))  # noqa: S314 - expat limits entity expansion
    except (zipfile.BadZipFile, KeyError, ElementTree.ParseError) as exc:
        raise DataError(f"{path}: not a readable DOCX file ({exc})") from exc
    paragraphs: list[str] = []
    for paragraph in root.iter(f"{_WORD}p"):
        pieces: list[str] = []
        for node in paragraph.iter():
            if node.tag == f"{_WORD}t" and node.text:
                pieces.append(node.text)
            elif node.tag == f"{_WORD}tab":
                pieces.append("\t")
            elif node.tag in {f"{_WORD}br", f"{_WORD}cr"}:
                pieces.append("\n")
        paragraphs.append("".join(pieces))
    return "\n".join(paragraphs)


def _read(path: Path) -> str:
    try:
        return path.read_text(encoding="utf-8", errors="replace")
    except OSError as exc:
        raise DataError(f"cannot read {path}: {exc}") from exc


def _tidy(text: str) -> str:
    lines = [line.rstrip() for line in text.replace("\r\n", "\n").replace("\r", "\n").split("\n")]
    return _BLANK_RUNS.sub("\n\n", "\n".join(lines)).strip()


class _TextParser(HTMLParser):
    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.parts: list[str] = []
        self._skipping = 0

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:  # noqa: ARG002
        if tag in _SKIPPED_TAGS:
            self._skipping += 1
        elif tag in _BLOCK_TAGS:
            self.parts.append("\n")

    def handle_endtag(self, tag: str) -> None:
        if tag in _SKIPPED_TAGS:
            self._skipping = max(self._skipping - 1, 0)
        elif tag in _BLOCK_TAGS:
            self.parts.append("\n")

    def handle_data(self, data: str) -> None:
        if not self._skipping:
            self.parts.append(re.sub(r"[ \t\r\n]+", " ", data))
