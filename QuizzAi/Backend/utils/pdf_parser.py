from collections import Counter
from dataclasses import dataclass
import logging
import re
from typing import List, Optional

import pymupdf

from config import Config

logger = logging.getLogger("quizzai.pdf")

_ocr_engine = None


class PDFProcessingError(ValueError):
    """Raised when a PDF is corrupted, encrypted, empty, or unreadable."""


@dataclass
class PDFExtractionResult:
    pages: List[dict]
    full_text: str
    page_count: int
    ocr_used: bool = False


def _get_ocr_engine():
    global _ocr_engine
    if _ocr_engine is not None:
        return _ocr_engine
    try:
        from rapidocr_onnxruntime import RapidOCR

        _ocr_engine = RapidOCR()
        return _ocr_engine
    except Exception as ex:
        logger.warning("OCR fallback unavailable (%s)", type(ex).__name__)
        return None


def _clean_page_lines(raw_pages: List[str]) -> List[str]:
    """Removes repeated boilerplate headers/footers across multi-page PDFs."""
    if len(raw_pages) < 3:
        return [re.sub(r"[ \t]+", " ", p).strip() for p in raw_pages]

    edge_line_counts: Counter = Counter()
    split_pages = []
    for p in raw_pages:
        lines = [ln.strip() for ln in p.splitlines() if ln.strip()]
        split_pages.append(lines)
        for edge_ln in (lines[:2] + lines[-2:]):
            if len(edge_ln) <= 80:
                edge_line_counts[edge_ln] += 1

    threshold = max(3, int(len(raw_pages) * 0.6))
    boilerplate = {ln for ln, cnt in edge_line_counts.items() if cnt >= threshold}

    cleaned = []
    for lines in split_pages:
        filtered = [ln for ln in lines if ln not in boilerplate]
        cleaned.append(re.sub(r"[ \t]+", " ", "\n".join(filtered)).strip())
    return cleaned


def _run_ocr_on_page(page) -> str:
    engine = _get_ocr_engine()
    if engine is None:
        return ""
    try:
        pix = page.get_pixmap(dpi=150)
        img_bytes = pix.tobytes("png")
        result, _ = engine(img_bytes)
        if not result:
            return ""
        return "\n".join(str(item[1]) for item in result if len(item) >= 2 and item[1]).strip()
    except Exception as ex:
        logger.warning("OCR page extraction failed: %s", type(ex).__name__)
        return ""


def extract_pages(filepath: str, enable_ocr: Optional[bool] = None) -> PDFExtractionResult:
    """
    Extracts text page-by-page with corrupted-PDF validation, duplicate boilerplate
    removal, and optional OCR fallback when a scanned PDF has no embedded text.
    """
    use_ocr = Config.ENABLE_OCR_FALLBACK if enable_ocr is None else enable_ocr

    try:
        doc = pymupdf.open(filepath)
    except Exception as ex:
        raise PDFProcessingError(f"Invalid or corrupted PDF file: {type(ex).__name__}") from ex

    try:
        if doc.is_encrypted and not doc.authenticate(""):
            raise PDFProcessingError("Encrypted PDF files are not supported.")

        page_count = len(doc)
        if page_count == 0:
            raise PDFProcessingError("The uploaded PDF contains zero pages.")

        raw_pages = [page.get_text("text") or "" for page in doc]
        cleaned_pages = _clean_page_lines(raw_pages)
        ocr_used = False

        # Trigger OCR fallback only if the PDF appears image-only / empty
        if not any(cleaned_pages) and use_ocr:
            ocr_pages = []
            for page in doc:
                ocr_text = _run_ocr_on_page(page)
                if ocr_text:
                    ocr_used = True
                ocr_pages.append(ocr_text)
            cleaned_pages = _clean_page_lines(ocr_pages)

        pages: List[dict] = []
        for idx, text in enumerate(cleaned_pages):
            if text:
                pages.append({
                    "page_number": idx + 1,
                    "text": text,
                    "ocr_used": ocr_used,
                })

        if not pages:
            raise PDFProcessingError(
                "Could not extract text from PDF (empty or scanned document without OCR)."
            )

        full_text = "\n\n".join(f"[Page {p['page_number']}]\n{p['text']}" for p in pages)
        return PDFExtractionResult(
            pages=pages,
            full_text=full_text,
            page_count=page_count,
            ocr_used=ocr_used,
        )
    finally:
        doc.close()


def extract_text(filepath: str) -> str:
    return extract_pages(filepath).full_text
