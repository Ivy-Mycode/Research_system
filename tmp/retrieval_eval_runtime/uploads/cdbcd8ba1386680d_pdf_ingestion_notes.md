# PDF Ingestion

## Parser Choice
PDF ingestion first uses pdfplumber and falls back to pypdf when extraction fails.

## Page Metadata
Each PDF chunk keeps source_name, doc_type=pdf, page, and chunk_index metadata.

## Text Cleaning
The parser removes blank pages, repeated headers, repeated footers, and excessive line breaks.

## Limitations
The MVP supports text PDFs only and does not run OCR on scanned documents.

## Retrieval Display
Retrieved evidence can display the source file and page number in the prompt context.
