from collections import Counter
from datetime import datetime
import hashlib
import logging
import math
import re
from typing import Dict, List, Optional, Tuple

import numpy as np
from sklearn.feature_extraction.text import HashingVectorizer

from config import Config
from utils import db

logger = logging.getLogger("quizzai.rag")

STOPWORDS = {
    "the", "a", "an", "is", "are", "was", "were", "in", "on", "at", "to",
    "for", "of", "and", "or", "with", "by", "from", "as", "that", "this",
    "it", "be", "what", "which", "who", "how", "why", "when", "where", "does",
    "do", "did", "can", "could", "would", "should", "about", "explain", "describe",
}


def preprocess_query(query: str) -> str:
    cleaned = re.sub(r"[^\w\s\-/.]", " ", (query or "").strip())
    return re.sub(r"\s+", " ", cleaned).strip()


def tokenize(text: str) -> List[str]:
    return [
        t
        for t in re.findall(r"[a-z0-9]+", (text or "").lower())
        if len(t) > 1 and t not in STOPWORDS
    ]


def normalize_scores(scores: List[float]) -> List[float]:
    if not scores:
        return []
    mn = min(scores)
    mx = max(scores)
    if mx <= 0.0 or math.isclose(mx, mn):
        return [0.0 for _ in scores]
    return [(s - mn) / (mx - mn) for s in scores]


class EmbeddingEngine:
    """Configurable, cache-backed lightweight embedding provider."""

    def __init__(self):
        self._st_model = None
        self._st_failed = False
        self._hash_word = HashingVectorizer(
            n_features=384,
            ngram_range=(1, 2),
            alternate_sign=False,
            norm=None,
            lowercase=True,
        )
        self._hash_char = HashingVectorizer(
            n_features=384,
            analyzer="char_wb",
            ngram_range=(3, 5),
            alternate_sign=False,
            norm=None,
            lowercase=True,
        )

    def _active_provider(self) -> str:
        pref = Config.EMBEDDING_PROVIDER
        if pref == "char_ngram":
            return "char_ngram"
        if pref in ("sentence_transformers", "auto") and not self._st_failed:
            if self._ensure_sentence_transformer() is not None:
                return f"st:{Config.EMBEDDING_MODEL}"
            if pref == "sentence_transformers":
                logger.warning("Requested sentence_transformers unavailable; falling back to char_ngram")
        return "char_ngram"

    def _ensure_sentence_transformer(self):
        if self._st_model is not None:
            return self._st_model
        if self._st_failed:
            return None
        try:
            from sentence_transformers import SentenceTransformer

            self._st_model = SentenceTransformer(Config.EMBEDDING_MODEL)
            logger.info("Loaded SentenceTransformer model=%s", Config.EMBEDDING_MODEL)
            return self._st_model
        except Exception as ex:
            self._st_failed = True
            logger.info("SentenceTransformer unavailable (%s); using char_ngram dense fallback", type(ex).__name__)
            return None

    def _encode_uncached(self, texts: List[str], provider_id: str) -> List[List[float]]:
        if provider_id.startswith("st:"):
            model = self._ensure_sentence_transformer()
            if model is not None:
                vecs = model.encode(texts, normalize_embeddings=True, show_progress_bar=False)
                return [v.astype(float).tolist() for v in vecs]

        # Stateless 768-dim word+char_wb dense L2-normalized semantic fallback
        w_mat = self._hash_word.transform(texts).toarray()
        c_mat = self._hash_char.transform(texts).toarray()
        combined = np.hstack([w_mat * 1.2, c_mat * 0.8])
        norms = np.linalg.norm(combined, axis=1, keepdims=True)
        norms[norms == 0] = 1.0
        combined = combined / norms
        return [row.astype(float).tolist() for row in combined]

    def embed_texts(self, texts: List[str], use_cache: bool = True) -> Tuple[List[List[float]], str]:
        if not texts:
            return [], self._active_provider()

        provider_id = self._active_provider()
        keys = [
            hashlib.sha256(f"{provider_id}:{t}".encode("utf-8")).hexdigest()
            for t in texts
        ]

        cached: Dict[str, List[float]] = {}
        if use_cache:
            try:
                cached = db.get_cached_embeddings(keys, provider_id)
            except Exception as ex:
                logger.warning("Embedding cache read skipped: %s", type(ex).__name__)

        missing_indices = [i for i, k in enumerate(keys) if k not in cached]
        if missing_indices:
            missing_texts = [texts[i] for i in missing_indices]
            computed = self._encode_uncached(missing_texts, provider_id)
            to_store: Dict[str, List[float]] = {}
            for idx, vec in zip(missing_indices, computed):
                cached[keys[idx]] = vec
                to_store[keys[idx]] = vec
            if use_cache:
                try:
                    db.save_cached_embeddings(to_store, provider_id, datetime.now().isoformat())
                except Exception as ex:
                    logger.warning("Embedding cache write skipped: %s", type(ex).__name__)

        return [cached[k] for k in keys], provider_id


embedding_engine = EmbeddingEngine()


def chunk_pages(
    pages: List[dict],
    doc_id: str,
    chunk_size: Optional[int] = None,
    overlap: Optional[int] = None,
) -> List[dict]:
    """Splits page-level extracted text into overlapping chunks preserving page and chunk metadata."""
    c_size = max(200, chunk_size or Config.CHUNK_SIZE)
    c_overlap = max(0, min(overlap if overlap is not None else Config.CHUNK_OVERLAP, c_size // 2))
    step = max(c_size - c_overlap, 150)

    chunks: List[dict] = []
    seen_texts = set()
    chunk_index = 0

    for p in pages:
        page_num = int(p.get("page_number", 1))
        text = re.sub(r"\s+", " ", p.get("text", "")).strip()
        if not text:
            continue

        start = 0
        while start < len(text):
            piece = text[start : start + c_size].strip()
            if piece and piece not in seen_texts:
                seen_texts.add(piece)
                chunks.append({
                    "chunk_id": f"{doc_id}_p{page_num}_c{chunk_index}",
                    "doc_id": doc_id,
                    "chunk_index": chunk_index,
                    "page_number": page_num,
                    "text": piece,
                })
                chunk_index += 1
            if start + c_size >= len(text):
                break
            start += step

    return chunks


def build_indexed_chunks(
    pages: List[dict],
    doc_id: str,
    chunk_size: Optional[int] = None,
    overlap: Optional[int] = None,
    use_cache: bool = True,
) -> List[dict]:
    chunks = chunk_pages(pages, doc_id=doc_id, chunk_size=chunk_size, overlap=overlap)
    if not chunks:
        return []
    vectors, model_id = embedding_engine.embed_texts(
        [c["text"] for c in chunks], use_cache=use_cache
    )
    for chunk, vec in zip(chunks, vectors):
        chunk["embedding"] = vec
        chunk["embedding_model"] = model_id
    return chunks


def score_bm25(chunks: List[dict], query: str) -> List[float]:
    if not chunks:
        return []
    query_tokens = tokenize(preprocess_query(query))
    if not query_tokens:
        return [0.0 for _ in chunks]

    tokenized_docs = [tokenize(c["text"]) for c in chunks]
    n_docs = len(chunks)
    avg_dl = sum(len(d) for d in tokenized_docs) / max(n_docs, 1)
    df: Counter = Counter()
    for doc in tokenized_docs:
        for term in set(doc):
            df[term] += 1

    k1, b = 1.5, 0.75
    scores: List[float] = []
    for doc in tokenized_docs:
        tf = Counter(doc)
        dl = len(doc) or 1
        score = 0.0
        for q in query_tokens:
            if q not in tf:
                continue
            idf = math.log((n_docs - df[q] + 0.5) / (df[q] + 0.5) + 1.0)
            num = tf[q] * (k1 + 1.0)
            den = tf[q] + k1 * (1.0 - b + b * (dl / avg_dl))
            score += idf * (num / den)
        scores.append(score)
    return scores


def score_semantic(chunks: List[dict], query: str, use_cache: bool = True) -> List[float]:
    if not chunks:
        return []
    clean_q = preprocess_query(query)
    if not clean_q:
        return [0.0 for _ in chunks]

    provider_id = embedding_engine._active_provider()
    # Ensure chunk embeddings match active provider (or re-encode cleanly from cache if missing/different)
    needs_embed = any(
        not c.get("embedding") or c.get("embedding_model") != provider_id
        for c in chunks
    )
    if needs_embed:
        chunk_vecs, _ = embedding_engine.embed_texts([c["text"] for c in chunks], use_cache=use_cache)
    else:
        chunk_vecs = [c["embedding"] for c in chunks]

    q_vecs, _ = embedding_engine.embed_texts([clean_q], use_cache=use_cache)
    q_vec = np.array(q_vecs[0], dtype=float)
    q_norm = np.linalg.norm(q_vec) or 1.0
    q_vec = q_vec / q_norm

    mat = np.array(chunk_vecs, dtype=float)
    mat_norms = np.linalg.norm(mat, axis=1, keepdims=True)
    mat_norms[mat_norms == 0] = 1.0
    mat = mat / mat_norms

    sims = (mat @ q_vec).tolist()
    # Clamp cosine similarities to [0, 1] for stable normalization
    return [max(0.0, float(s)) for s in sims]


def _rerank_phrase_boost(chunk_text: str, query_tokens: List[str]) -> float:
    if len(query_tokens) < 2:
        return 0.0
    lower = chunk_text.lower()
    bigrams = [f"{query_tokens[i]} {query_tokens[i + 1]}" for i in range(len(query_tokens) - 1)]
    hits = sum(1 for bg in bigrams if bg in lower)
    return 0.08 * (hits / max(len(bigrams), 1))


def retrieve_chunks(
    chunks: List[dict],
    query: str,
    top_k: Optional[int] = None,
    mode: str = "hybrid",
    alpha: Optional[float] = None,
    rerank: bool = True,
    preserve_doc_order: bool = False,
) -> List[dict]:
    """
    Retrieves top-k chunks using `bm25`, `semantic`, or `hybrid` ranking with source metadata.
    """
    if not chunks:
        return []

    k = min(top_k or Config.RETRIEVAL_TOP_K, len(chunks))
    w_sem = Config.HYBRID_ALPHA if alpha is None else alpha
    w_bm25 = 1.0 - w_sem

    bm25_raw = score_bm25(chunks, query) if mode in ("bm25", "hybrid") else [0.0] * len(chunks)
    sem_raw = score_semantic(chunks, query) if mode in ("semantic", "hybrid") else [0.0] * len(chunks)

    bm25_norm = normalize_scores(bm25_raw)
    sem_norm = normalize_scores(sem_raw)
    q_tokens = tokenize(preprocess_query(query))

    ranked = []
    for i, c in enumerate(chunks):
        if mode == "bm25":
            base = bm25_norm[i] if any(bm25_raw) else 0.0
        elif mode == "semantic":
            base = sem_norm[i] if any(sem_raw) else 0.0
        else:
            base = w_sem * sem_norm[i] + w_bm25 * bm25_norm[i]

        boost = _rerank_phrase_boost(c["text"], q_tokens) if (rerank and base > 0) else 0.0
        final_score = base + boost
        ranked.append({
            "chunk_id": c["chunk_id"],
            "doc_id": c.get("doc_id", ""),
            "chunk_index": c.get("chunk_index", i),
            "page_number": c.get("page_number", 1),
            "text": c["text"],
            "score": round(final_score, 4),
            "bm25_score": round(bm25_raw[i], 4),
            "semantic_score": round(sem_raw[i], 4),
        })

    ranked.sort(key=lambda item: (-item["score"], item["chunk_index"]))
    selected = ranked[:k]
    if preserve_doc_order:
        selected.sort(key=lambda item: item["chunk_index"])
    return selected
