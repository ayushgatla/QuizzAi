# QuizzAi — Retrieval & Evaluation Benchmark

All retrieval metrics below were measured directly by running [`QuizzAi/Backend/eval_rag.py`](QuizzAi/Backend/eval_rag.py) against an 8-page multi-domain technical PDF dataset (computer networking, cellular biology, relational databases) and 15 representative exact-term and paraphrased queries.

---

## 1. Hybrid RAG Benchmark (`eval_rag.py`)

### Configuration
- **Chunking:** `chunk_size=450`, `overlap=80`, total `chunks=8`
- **BM25:** `k1=1.5`, `b=0.75` with English stopword filtering
- **Hybrid Ranking:** `0.55 * semantic_norm + 0.45 * bm25_norm + phrase_rerank_boost`

### Results: `sentence_transformers` (`st:all-MiniLM-L6-v2`, 384-dim)
- **Indexing time (cold):** `7769.35 ms` (model load + 8 embeddings)

| Top-K | Mode | Recall@K | Precision@K | MRR | Avg Latency (ms) |
|------:|------|---------:|------------:|----:|-----------------:|
| 1 | `bm25` | 0.7333 | 0.7333 | 0.7333 | 0.360 |
| 1 | `semantic` | 0.8000 | 0.8000 | 0.8000 | 18.233 |
| 1 | **`hybrid`** | **0.8667** | **0.8667** | **0.8667** | **3.476** |
| 2 | `bm25` | 0.8667 | 0.4333 | 0.8000 | 0.284 |
| 2 | `semantic` | 1.0000 | 0.5000 | 0.9000 | 3.158 |
| 2 | **`hybrid`** | **1.0000** | **0.5000** | **0.9333** | **3.856** |
| 3 | `bm25` | 0.8667 | 0.2889 | 0.8000 | 0.334 |
| 3 | `semantic` | 1.0000 | 0.3333 | 0.9000 | 2.672 |
| 3 | **`hybrid`** | **1.0000** | **0.3333** | **0.9333** | **4.502** |

### Results: `char_ngram` (`HashingVectorizer` word+char_wb, 768-dim lightweight fallback)
- **Indexing time:** `15.77 ms`

| Top-K | Mode | Recall@K | Precision@K | MRR | Avg Latency (ms) |
|------:|------|---------:|------------:|----:|-----------------:|
| 1 | `bm25` | 0.7333 | 0.7333 | 0.7333 | 0.345 |
| 1 | `semantic` | 0.8667 | 0.8667 | 0.8667 | 8.327 |
| 1 | `hybrid` | 0.7333 | 0.7333 | 0.7333 | 3.059 |
| 2 | `bm25` | 0.8667 | 0.4333 | 0.8000 | 0.293 |
| 2 | `semantic` | 0.9333 | 0.4667 | 0.9000 | 2.901 |
| 2 | `hybrid` | 0.8667 | 0.4333 | 0.8000 | 3.399 |
| 3 | `bm25` | 0.8667 | 0.2889 | 0.8000 | 0.364 |
| 3 | `semantic` | 0.9333 | 0.3111 | 0.9000 | 3.205 |
| 3 | `hybrid` | 0.9333 | 0.3111 | 0.8222 | 3.017 |

### Takeaways
1. With `all-MiniLM-L6-v2`, **hybrid retrieval** outperforms BM25-only on every Top-K setting (`Recall@1`: `0.8667` vs `0.7333`, `MRR@2`: `0.9333` vs `0.8000`), while SQLite embedding caching keeps cached query latency around `~3–4 ms`.
2. In slim Docker/container builds where `sentence-transformers` (PyTorch) is omitted, `char_ngram` still indexes in `< 16 ms` and provides morphological/subword semantic matching alongside BM25.

---

## 2. Answer Evaluation & Partial-Credit Consistency

Tested via `tests/test_ai_and_adaptive.py` against configurable rubric thresholds (`Config.RUBRIC_CORRECT_MIN=90`, `RUBRIC_MOSTLY_CORRECT_MIN=70`, `RUBRIC_PARTIAL_MIN=30`):

| Test Case | Score | Mapped Status | Verified Behavior |
|---|---:|---|---|
| Paraphrased complete answer | 95 | `correct` | Valid paraphrasing receives full credit |
| Essay omitting one sub-point | 82 | `mostly_correct` | Reports `missing_concepts` + improvement tip |
| Incomplete concept answer | 55–60 | `partial` | Contributes proportional credit to topic proficiency |
| Wrong protocol/fact claim | 10 | `not_correct` | Flags `incorrect_concepts` without crashing |

### Known Evaluation Limitations
- Subjective grading scores originate from the Groq LLM (`temperature=0.15`) and are then deterministically mapped onto rubric bands (`classify_rubric_score`); deterministic rubric tests use mocked LLM outputs to keep CI free of paid/network dependencies.
- Very short 1-sentence queries may still benefit from `sentence-transformers` over `char_ngram` when heavily paraphrased.
