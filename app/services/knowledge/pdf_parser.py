from __future__ import annotations

import io
import re
from collections import Counter
from dataclasses import dataclass


@dataclass(slots=True)
class PdfPageText:
    page: int
    text: str


@dataclass(slots=True)
class PdfParseResult:
    parser: str
    pages: list[PdfPageText]


def extract_pdf_pages(filename: str, content: bytes) -> PdfParseResult:
    del filename

    errors: list[str] = []
    for parser_name, parser in (
        ("pdfplumber", _extract_with_pdfplumber),
        ("pypdf", _extract_with_pypdf),
    ):
        try:
            raw_pages = parser(content)
            pages = _post_process_pages(raw_pages)
            if pages:
                return PdfParseResult(parser=parser_name, pages=pages)
        except ImportError as exc:
            errors.append(f"{parser_name}: {exc}")
        except Exception as exc:
            errors.append(f"{parser_name}: {exc}")

    joined_errors = "; ".join(errors) if errors else "未获取到可读文本"
    raise ValueError(f"PDF 解析失败，请确认已安装 pdfplumber 或 pypdf，且 PDF 为文本型文档。{joined_errors}")


def clean_pdf_page_text(text: str) -> str:
    normalized = (text or "").replace("\r\n", "\n").replace("\r", "\n")
    normalized = re.sub(r"[ \t]+", " ", normalized)
    normalized = re.sub(r"\n{3,}", "\n\n", normalized)
    lines = [line.strip() for line in normalized.split("\n")]
    return "\n".join(line for line in lines if line).strip()


def _extract_with_pdfplumber(content: bytes) -> list[str]:
    import pdfplumber

    pages: list[str] = []
    with pdfplumber.open(io.BytesIO(content)) as pdf:
        for page in pdf.pages:
            pages.append(page.extract_text() or "")
    return pages


def _extract_with_pypdf(content: bytes) -> list[str]:
    from pypdf import PdfReader

    reader = PdfReader(io.BytesIO(content))
    return [(page.extract_text() or "") for page in reader.pages]


def _post_process_pages(raw_pages: list[str]) -> list[PdfPageText]:
    indexed_pages = [
        PdfPageText(page=index + 1, text=clean_pdf_page_text(text))
        for index, text in enumerate(raw_pages)
    ]
    indexed_pages = [page for page in indexed_pages if page.text]
    if not indexed_pages:
        return []
    return _strip_repeated_page_margins(indexed_pages)


def _strip_repeated_page_margins(pages: list[PdfPageText]) -> list[PdfPageText]:
    header_counter = Counter()
    footer_counter = Counter()
    page_lines: dict[int, list[str]] = {}

    for page in pages:
        lines = [line.strip() for line in page.text.split("\n") if line.strip()]
        page_lines[page.page] = lines
        if not lines:
            continue
        header_counter[lines[0]] += 1
        footer_counter[lines[-1]] += 1

    repeated_headers = {
        line
        for line, count in header_counter.items()
        if count >= 2 and len(line) >= 4
    }
    repeated_footers = {
        line
        for line, count in footer_counter.items()
        if count >= 2 and len(line) >= 2
    }

    cleaned_pages: list[PdfPageText] = []
    for page in pages:
        lines = list(page_lines.get(page.page, []))
        if lines and lines[0] in repeated_headers:
            lines = lines[1:]
        if lines and (lines[-1] in repeated_footers or _looks_like_page_number(lines[-1])):
            lines = lines[:-1]
        cleaned = "\n".join(lines).strip()
        if cleaned:
            cleaned_pages.append(PdfPageText(page=page.page, text=cleaned))
    return cleaned_pages


def _looks_like_page_number(line: str) -> bool:
    normalized = line.strip().lower()
    if re.fullmatch(r"\d{1,4}", normalized):
        return True
    if re.fullmatch(r"\d{1,4}\s*/\s*\d{1,4}", normalized):
        return True
    return bool(re.fullmatch(r"page\s+\d{1,4}", normalized))
