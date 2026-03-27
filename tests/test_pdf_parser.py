from app.services.knowledge.pdf_parser import PdfPageText, clean_pdf_page_text, extract_pdf_pages


def test_clean_pdf_page_text_normalizes_whitespace():
    text = "  Header  \r\n\r\n第一段内容   \n\n\n第二段内容\t\t"
    cleaned = clean_pdf_page_text(text)
    assert cleaned == "Header\n第一段内容\n第二段内容"


def test_extract_pdf_pages_removes_repeated_headers_and_footers(monkeypatch):
    def fake_pdfplumber(_: bytes) -> list[str]:
        return [
            "Monthly Report\n第一页正文\n1",
            "Monthly Report\n第二页正文\n2",
        ]

    monkeypatch.setattr("app.services.knowledge.pdf_parser._extract_with_pdfplumber", fake_pdfplumber)
    monkeypatch.setattr("app.services.knowledge.pdf_parser._extract_with_pypdf", lambda _: [])

    result = extract_pdf_pages("report.pdf", b"%PDF-1.4")

    assert result.parser == "pdfplumber"
    assert result.pages == [
        PdfPageText(page=1, text="第一页正文"),
        PdfPageText(page=2, text="第二页正文"),
    ]
