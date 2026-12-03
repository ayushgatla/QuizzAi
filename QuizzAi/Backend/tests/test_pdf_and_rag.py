from unittest.mock import patch

import pymupdf

from config import Config
from tests.jwt_helpers import make_jwt
from utils import db, rag
from utils.pdf_parser import PDFProcessingError, extract_pages


def _auth(token: str) -> dict:
    return {"Authorization": f"Bearer {token}"}


def _make_multipage_pdf(page_texts: list[str]) -> bytes:
    doc = pymupdf.open()
    for txt in page_texts:
        page = doc.new_page()
        if txt:
            page.insert_text((72, 72), txt)
    raw = doc.tobytes()
    doc.close()
    return raw


def test_pdf_upload_valid_multipage_preserves_pages_and_strips_headers(isolated_app):
    token = make_jwt(sub="pdf-user-1")
    chat_id = isolated_app.post("/session", headers=_auth(token)).json()["chat_id"]

    pages = [
        "CS101 Lecture Notes\nRIP uses hop count metric with maximum 15.",
        "CS101 Lecture Notes\nOSPF divides an AS into areas with Dijkstra SPF.",
        "CS101 Lecture Notes\nBGP routes between autonomous systems over TCP.",
    ]
    res = isolated_app.post(
        f"/api/pdf/upload/{chat_id}",
        files={"file": ("net.pdf", _make_multipage_pdf(pages), "application/pdf")},
        headers=_auth(token),
    )
    assert res.status_code == 200, res.text
    body = res.json()
    assert body["page_count"] == 3
    assert body["chunks_created"] >= 3

    chunks = db.load_chunks_for_user(chat_id, "pdf-user-1")
    assert {c["page_number"] for c in chunks} == {1, 2, 3}
    # Repeated boilerplate line across >= 60% of 3+ pages should be stripped
    assert all("CS101 Lecture Notes" not in c["text"] for c in chunks)


def test_pdf_upload_empty_corrupted_and_large_rejected(isolated_app):
    token = make_jwt(sub="pdf-user-2")
    chat_id = isolated_app.post("/session", headers=_auth(token)).json()["chat_id"]

    # Empty bytes
    r_empty = isolated_app.post(
        f"/api/pdf/upload/{chat_id}",
        files={"file": ("empty.pdf", b"", "application/pdf")},
        headers=_auth(token),
    )
    assert r_empty.status_code == 400

    # Corrupted bytes
    r_bad = isolated_app.post(
        f"/api/pdf/upload/{chat_id}",
        files={"file": ("bad.pdf", b"not-a-real-pdf-header", "application/pdf")},
        headers=_auth(token),
    )
    assert r_bad.status_code == 400

    # Oversized PDF
    old_max = Config.MAX_PDF_SIZE
    Config.MAX_PDF_SIZE = 100
    try:
        big_pdf = _make_multipage_pdf(["Valid PDF exceeding 100 bytes limit."])
        r_big = isolated_app.post(
            f"/api/pdf/upload/{chat_id}",
            files={"file": ("big.pdf", big_pdf, "application/pdf")},
            headers=_auth(token),
        )
        assert r_big.status_code == 400
        assert "maximum allowed size" in r_big.json()["detail"].lower()
    finally:
        Config.MAX_PDF_SIZE = old_max


def test_scanned_pdf_ocr_fallback_and_disabled_behavior(tmp_path):
    # Create an image-only PDF (1 blank/pixmap page with no embedded text)
    doc = pymupdf.open()
    page = doc.new_page()
    # Draw a black rectangle so page exists but has zero text objects
    page.draw_rect(pymupdf.Rect(50, 50, 150, 100), color=(0, 0, 0), fill=(0, 0, 0))
    pdf_path = tmp_path / "scanned.pdf"
    doc.save(str(pdf_path))
    doc.close()

    # Without OCR, empty/scanned PDF raises PDFProcessingError
    try:
        extract_pages(str(pdf_path), enable_ocr=False)
        assert False, "Expected PDFProcessingError when OCR is disabled on scanned PDF"
    except PDFProcessingError:
        pass

    # With OCR fallback mocked, scanned text is extracted and flagged ocr_used=True
    with patch("utils.pdf_parser._run_ocr_on_page", return_value="Scanned lecture text about OSPF."):
        res = extract_pages(str(pdf_path), enable_ocr=True)
        assert res.ocr_used is True
        assert "OSPF" in res.full_text
        assert res.pages[0]["page_number"] == 1


def test_hybrid_rag_bm25_semantic_cache_and_missing_context(isolated_app):
    pages = [
        {"page_number": 1, "text": "RIP uses hop count metric with maximum 15 hops."},
        {"page_number": 2, "text": "Cellular respiration occurs in mitochondria generating ATP."},
        {"page_number": 3, "text": "Third Normal Form removes transitive functional dependencies."},
    ]
    chunks_first = rag.build_indexed_chunks(pages, doc_id="doc1", chunk_size=300, overlap=40, use_cache=True)
    assert len(chunks_first) == 3
    assert all(c["embedding"] is not None for c in chunks_first)

    # Second run should hit SQLite embedding_cache without recomputing
    with patch.object(rag.embedding_engine, "_encode_uncached", side_effect=AssertionError("Cache miss!")):
        chunks_cached = rag.build_indexed_chunks(pages, doc_id="doc1", chunk_size=300, overlap=40, use_cache=True)
        assert len(chunks_cached) == 3

    # BM25 retrieval
    bm25_hits = rag.retrieve_chunks(chunks_first, "hop count RIP", top_k=1, mode="bm25")
    assert bm25_hits[0]["page_number"] == 1
    assert bm25_hits[0]["chunk_id"] == chunks_first[0]["chunk_id"]

    # Semantic retrieval
    sem_hits = rag.retrieve_chunks(chunks_first, "mitochondria ATP energy", top_k=1, mode="semantic")
    assert sem_hits[0]["page_number"] == 2

    # Hybrid retrieval
    hyb_hits = rag.retrieve_chunks(chunks_first, "transitive dependencies normal form", top_k=1, mode="hybrid")
    assert hyb_hits[0]["page_number"] == 3

    # Missing / unrelated context returns bounded scores without crashing
    miss_hits = rag.retrieve_chunks(chunks_first, "quantum chromodynamics quarks", top_k=2, mode="hybrid")
    assert len(miss_hits) == 2
    assert all(h["bm25_score"] == 0.0 for h in miss_hits)
