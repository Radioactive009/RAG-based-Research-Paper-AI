from __future__ import annotations

import os
from pathlib import Path
from typing import List

import fitz
from langchain_core.documents import Document

DEFAULT_TESSERACT_PATH = Path(r"C:\Program Files\Tesseract-OCR\tesseract.exe")


def _configure_tesseract() -> tuple[object | None, str | None]:
    """Configure pytesseract without relying on system PATH."""
    try:
        import pytesseract
    except ImportError:
        return None, "pytesseract is not installed"

    if DEFAULT_TESSERACT_PATH.exists():
        pytesseract.pytesseract.tesseract_cmd = str(DEFAULT_TESSERACT_PATH)
        return pytesseract, None

    return None, f"Tesseract not found at: {DEFAULT_TESSERACT_PATH}"


def _normalize_text(text: str) -> str:
    lines = [line.strip() for line in text.splitlines()]
    return "\n".join(line for line in lines if line).strip()


def _extract_text_with_pymupdf(pdf_path: Path) -> List[Document]:
    docs: List[Document] = []

    with fitz.open(pdf_path) as pdf:
        for page_number, page in enumerate(pdf, start=1):
            text = _normalize_text(page.get_text("text"))
            if text:
                docs.append(
                    Document(
                        page_content=text,
                        metadata={
                            "source": str(pdf_path),
                            "file_name": pdf_path.name,
                            "page": page_number,
                            "extraction_method": "pymupdf",
                        },
                    )
                )

    return docs


def _extract_text_with_ocr(pdf_path: Path) -> List[Document]:
    pytesseract, error = _configure_tesseract()
    if pytesseract is None:
        print(f"OCR unavailable for {pdf_path.name}: {error}")
        return []

    try:
        from PIL import Image
    except ImportError:
        print(f"OCR unavailable for {pdf_path.name}: Pillow is not installed")
        return []

    docs: List[Document] = []

    with fitz.open(pdf_path) as pdf:
        for page_number, page in enumerate(pdf, start=1):
            pix = page.get_pixmap(matrix=fitz.Matrix(2, 2), alpha=False)
            image = Image.frombytes("RGB", [pix.width, pix.height], pix.samples)
            text = _normalize_text(pytesseract.image_to_string(image))

            if text:
                docs.append(
                    Document(
                        page_content=text,
                        metadata={
                            "source": str(pdf_path),
                            "file_name": pdf_path.name,
                            "page": page_number,
                            "extraction_method": "ocr",
                        },
                    )
                )

    return docs


def load_documents(data_dir: str | os.PathLike | None = None) -> List[Document]:
    base_dir = Path(__file__).resolve().parent.parent
    pdf_dir = Path(data_dir) if data_dir else base_dir / "data"

    if not pdf_dir.exists():
        raise FileNotFoundError(f"Data directory not found: {pdf_dir}")

    pdf_files = sorted(path for path in pdf_dir.iterdir() if path.suffix.lower() == ".pdf")
    if not pdf_files:
        raise FileNotFoundError(f"No PDF files found in: {pdf_dir}")

    all_documents: List[Document] = []

    for pdf_path in pdf_files:
        print(f"\nProcessing: {pdf_path.name}")

        docs = _extract_text_with_pymupdf(pdf_path)
        if docs:
            print(f"  PyMuPDF extracted {len(docs)} pages with text")
        else:
            print("  PyMuPDF found no extractable text, trying OCR...")
            docs = _extract_text_with_ocr(pdf_path)
            if docs:
                print(f"  OCR extracted {len(docs)} pages with text")

        if not docs:
            print(f"  Skipping {pdf_path.name}: no text could be extracted")
            continue

        all_documents.extend(docs)

    non_empty_documents = [doc for doc in all_documents if doc.page_content.strip()]

    if not non_empty_documents:
        raise ValueError(
            "No text could be extracted from any PDF. "
            "Use searchable PDFs or install OCR dependencies correctly."
        )

    print(f"\nTotal non-empty documents loaded: {len(non_empty_documents)}")
    return non_empty_documents


if __name__ == "__main__":
    documents = load_documents()
    print("\nSample text:\n")
    print(documents[0].page_content[:1000])
