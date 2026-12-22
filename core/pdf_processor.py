from html.parser import HTMLParser
from pathlib import Path
from typing import Dict, List
import pymupdf as fitz
from langchain_text_splitters import RecursiveCharacterTextSplitter
from docx import Document

MAX_PDF_BYTES = 100 * 1024 * 1024  # 100 MB
SUPPORTED_DOCUMENT_EXTENSIONS = {
    ".pdf",
    ".docx",
    ".txt",
    ".md",
    ".markdown",
    ".csv",
    ".tsv",
    ".json",
    ".yaml",
    ".yml",
    ".xml",
    ".html",
    ".htm",
    ".rtf",
    ".log",
    ".text",
    ".tex",
}


class _TextHTMLParser(HTMLParser):
    def __init__(self):
        super().__init__()
        self.parts: List[str] = []

    def handle_data(self, data: str) -> None:
        if data.strip():
            self.parts.append(data)


def _read_text_file(file_path: str) -> str:
    path = Path(file_path)
    try:
        return path.read_text(encoding="utf-8")
    except UnicodeDecodeError:
        return path.read_text(encoding="utf-8-sig", errors="replace")


def _extract_docx(file_path: str) -> str:
    document = Document(file_path)
    sections: List[str] = []
    for paragraph in document.paragraphs:
        if paragraph.text.strip():
            sections.append(paragraph.text.strip())
    for table in document.tables:
        for row in table.rows:
            sections.append(" | ".join(cell.text.strip() for cell in row.cells))
    return "\n\n".join(sections)


def _extract_html(file_path: str) -> str:
    parser = _TextHTMLParser()
    parser.feed(_read_text_file(file_path))
    return "\n".join(parser.parts)


def _extract_rtf(file_path: str) -> str:
    raw = _read_text_file(file_path)
    text = raw
    text = text.replace("\\par", "\n").replace("\\tab", "\t")
    text = "".join(
        char
        for char in text
        if char in "\t\n\r" or ord(char) >= 32
    )
    import re
    text = re.sub(r"\\'[0-9a-fA-F]{2}", "", text)
    text = re.sub(r"\\[a-zA-Z]+-?\d*", "", text)
    text = re.sub(r"[{}]", "", text)
    return text.strip()


def validate_pdf_size(file_path: str) -> int:
    path = Path(file_path)
    if not path.exists():
        raise FileNotFoundError(f"PDF not found: {file_path}")
    size = path.stat().st_size
    if size > MAX_PDF_BYTES:
        raise ValueError(f"PDF exceeds 100 MB limit ({size / (1024 * 1024):.2f} MB).")
    return size


def extract_and_chunk_pdf(
    file_path: str,
    chunk_size: int = 900,
    chunk_overlap: int = 150,
    batch_pages: int = 25,
    source_name: str = None,
) -> List[Dict]:
    """Stream-extracts text from a PDF up to 100 MB and returns chunks with metadata."""
    validate_pdf_size(file_path)
    source_name = source_name or Path(file_path).name

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=["\n\n", "\n", ". ", " ", ""],
    )

    chunks: List[Dict] = []
    doc = fitz.open(file_path)
    try:
        total_pages = len(doc)
        for start in range(0, total_pages, batch_pages):
            end = min(start + batch_pages, total_pages)
            for page_idx in range(start, end):
                page = doc.load_page(page_idx)
                text = page.get_text("text").strip()
                if not text:
                    continue
                page_chunks = splitter.split_text(text)
                for idx, chunk_text in enumerate(page_chunks):
                    chunks.append(
                        {
                            "id": f"{source_name}_p{page_idx + 1}_c{idx}",
                            "text": chunk_text,
                            "metadata": {
                                "source": source_name,
                                "page": page_idx + 1,
                                "chunk_index": idx,
                            },
                        }
                    )
    finally:
        doc.close()

    return chunks


def extract_and_chunk_document(
    file_path: str,
    chunk_size: int = 900,
    chunk_overlap: int = 150,
    source_name: str = None,
) -> List[Dict]:
    """Extract text from PDF, Word, or plain-text documents and split it into chunks."""
    validate_pdf_size(file_path)
    path = Path(file_path)
    display_name = source_name or path.name
    extension = path.suffix.lower()
    if extension not in SUPPORTED_DOCUMENT_EXTENSIONS:
        raise ValueError(
            f"Unsupported document type '{extension or '(none)'}'. "
            f"Supported types: {', '.join(sorted(SUPPORTED_DOCUMENT_EXTENSIONS))}"
        )

    if extension == ".pdf":
        return extract_and_chunk_pdf(
            file_path,
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            source_name=display_name,
        )

    if extension == ".docx":
        text = _extract_docx(file_path)
    elif extension in {".html", ".htm"}:
        text = _extract_html(file_path)
    elif extension == ".rtf":
        text = _extract_rtf(file_path)
    else:
        text = _read_text_file(file_path)

    text = text.strip()
    if not text:
        raise ValueError(f"No readable text found in {display_name}.")

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=["\n\n", "\n", ". ", " ", ""],
    )

    chunks = []
    for idx, chunk_text in enumerate(splitter.split_text(text)):
        chunks.append(
            {
                "id": f"{display_name}_p1_c{idx}",
                "text": chunk_text,
                "metadata": {
                    "source": display_name,
                    "page": 1,
                    "chunk_index": idx,
                    "document_type": extension.lstrip("."),
                },
            }
        )
    return chunks
