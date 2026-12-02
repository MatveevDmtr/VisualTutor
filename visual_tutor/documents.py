from io import BytesIO

from pypdf import PdfReader
from pypdf.errors import PyPdfError

MAX_DOCUMENT_BYTES = 10 * 1024 * 1024
MAX_PAGES = 200
MAX_TEXT = 600_000


def extract(name: str, data: bytes) -> list[tuple[str, int]]:
    if len(data) > MAX_DOCUMENT_BYTES:
        raise ValueError("document exceeds 10 MiB")
    suffix = name.lower().rsplit(".", 1)[-1]
    if suffix == "pdf":
        try:
            pdf = PdfReader(BytesIO(data))
            if pdf.is_encrypted:
                raise ValueError("encrypted PDFs are unsupported")
            if len(pdf.pages) > MAX_PAGES:
                raise ValueError("PDF exceeds 200 pages")
            pages = (page.extract_text() or "" for page in pdf.pages)
            return _passages(pages)
        except (PyPdfError, OSError, RecursionError) as exc:
            raise ValueError("invalid PDF") from exc
    if suffix not in ("txt", "md"):
        raise ValueError("supported formats: PDF, UTF-8 TXT, Markdown")
    try:
        return _passages([data.decode("utf-8-sig")])
    except UnicodeError as exc:
        raise ValueError("text document must use UTF-8") from exc


def _passages(pages) -> list[tuple[str, int]]:
    result = []
    total = 0
    for number, page in enumerate(pages, 1):
        text = " ".join(page.split())
        total += len(text)
        if total > MAX_TEXT:
            raise ValueError("document text exceeds processing limit")
        words = text.split()
        for start in range(0, len(words), 180):
            result.append((" ".join(words[start : start + 210]), number))
    if not result:
        raise ValueError("no text found. For scanned PDFs, extract text with local OCR before uploading.")
    return result
