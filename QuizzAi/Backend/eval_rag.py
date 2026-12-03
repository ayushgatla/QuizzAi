"""
Retrieval benchmark comparing BM25-only, Semantic-only, and Hybrid (BM25 + Dense Embeddings)
across both `all-MiniLM-L6-v2` (SentenceTransformers) and `char_ngram` (lightweight fallback).
"""

import os
import sys
import tempfile
import time
from typing import List

sys.path.insert(0, os.path.dirname(__file__))

tmp_db = os.path.join(tempfile.gettempdir(), "quizzai_eval_rag.db")
os.environ["DB_PATH"] = tmp_db

from config import Config
from utils import db
from utils.rag import build_indexed_chunks, retrieve_chunks


SAMPLE_PAGES = [
    {
        "page_number": 1,
        "text": (
            "Routing Information Protocol (RIP) is a distance-vector intradomain routing protocol. "
            "It uses hop count as its sole routing metric. The maximum usable hop count in RIP is 15, "
            "and a hop count of 16 signifies that the destination network is unreachable (infinity). "
            "RIP routers broadcast their entire routing tables every 30 seconds over UDP port 520."
        ),
    },
    {
        "page_number": 2,
        "text": (
            "Open Shortest Path First (OSPF) is a link-state interior gateway protocol based on Dijkstra's "
            "shortest path first algorithm. An Autonomous System can be partitioned into hierarchical OSPF areas "
            "connected via a backbone area (Area 0). OSPF computes path cost from link bandwidth and delay, "
            "and exchanges Link State Advertisements (LSAs) using multicast updates."
        ),
    },
    {
        "page_number": 3,
        "text": (
            "OSPF defines several network link types: a point-to-point link connects exactly two routers "
            "without needing a network address; a transient link connects multiple routers where one acts as "
            "the Designated Router (DR); and a stub link attaches to only one router so all traffic enters "
            "and exits through that single gateway."
        ),
    },
    {
        "page_number": 4,
        "text": (
            "Border Gateway Protocol (BGP) handles interdomain routing between different Autonomous Systems "
            "across the global Internet. Unlike interior protocols, BGP is a path-vector protocol running over "
            "TCP port 179. Route selection evaluates policy attributes such as AS-PATH length, LOCAL_PREF, and MED."
        ),
    },
    {
        "page_number": 5,
        "text": (
            "Transmission Control Protocol (TCP) provides reliable, ordered, byte-stream delivery using a "
            "three-way handshake (SYN, SYN-ACK, ACK). Congestion control algorithms such as AIMD, slow start, "
            "and fast retransmit adjust the congestion window to prevent packet loss from overwhelming links."
        ),
    },
    {
        "page_number": 6,
        "text": (
            "Cellular respiration in eukaryotic cells occurs primarily inside mitochondria, converting glucose "
            "and oxygen into adenosine triphosphate (ATP), carbon dioxide, and water. Glycolysis takes place in "
            "the cytoplasm, followed by the citric acid cycle and oxidative phosphorylation."
        ),
    },
    {
        "page_number": 7,
        "text": (
            "Photosynthesis in plant cells occurs inside chloroplasts. Chlorophyll pigments capture solar photons "
            "to drive light-dependent reactions in thylakoid membranes, splitting water to release oxygen and "
            "producing ATP and NADPH to fix carbon dioxide in the Calvin cycle."
        ),
    },
    {
        "page_number": 8,
        "text": (
            "Relational database normalization eliminates update anomalies and redundant storage. First Normal Form "
            "enforces atomic attribute values, Second Normal Form removes partial functional dependencies on composite "
            "keys, and Third Normal Form removes transitive dependencies among non-key attributes."
        ),
    },
]

EVAL_QUERIES = [
    {"query": "What hop count means unreachable in RIP?", "expected_pages": {1}},
    {"query": "How do routers prevent infinite loops when distance exceeds fifteen?", "expected_pages": {1}},
    {"query": "Which interior protocol runs Dijkstra algorithm and divides an AS into areas?", "expected_pages": {2}},
    {"query": "How are link state updates distributed within a hierarchical backbone?", "expected_pages": {2}},
    {"query": "Explain the difference between a transient link and a stub link in OSPF.", "expected_pages": {3}},
    {"query": "Which connection attaches to just one router for all incoming and outgoing packets?", "expected_pages": {3}},
    {"query": "Which path-vector protocol connects separate autonomous systems over TCP?", "expected_pages": {4}},
    {"query": "How does the Internet exchange routes across independent organizational networks?", "expected_pages": {4}},
    {"query": "How does TCP establish a connection and avoid network overload?", "expected_pages": {5}},
    {"query": "Explain slow start and the three-step connection setup.", "expected_pages": {5}},
    {"query": "Where is ATP synthesized from glucose in animal and plant cells?", "expected_pages": {6}},
    {"query": "Which organelle acts as the powerhouse producing cellular energy?", "expected_pages": {6}},
    {"query": "How do plants convert sunlight into chemical sugars?", "expected_pages": {7}},
    {"query": "What is the difference between 2NF and 3NF in SQL schema design?", "expected_pages": {8}},
    {"query": "How do we remove transitive dependencies and duplicate table anomalies?", "expected_pages": {8}},
]


def evaluate_mode(chunks: List[dict], mode: str, k: int) -> dict:
    recalls = []
    precisions = []
    rrs = []
    latencies_ms = []

    for item in EVAL_QUERIES:
        t0 = time.perf_counter()
        results = retrieve_chunks(chunks, item["query"], top_k=k, mode=mode)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        latencies_ms.append(elapsed_ms)

        retrieved_pages = [r["page_number"] for r in results]
        expected = item["expected_pages"]

        hits = sum(1 for p in set(retrieved_pages) if p in expected)
        recalls.append(hits / len(expected))
        precisions.append(sum(1 for p in retrieved_pages if p in expected) / max(len(retrieved_pages), 1))

        rr = 0.0
        for rank, p in enumerate(retrieved_pages, start=1):
            if p in expected:
                rr = 1.0 / rank
                break
        rrs.append(rr)

    n = len(EVAL_QUERIES)
    return {
        "mode": mode,
        "k": k,
        "recall_at_k": round(sum(recalls) / n, 4),
        "precision_at_k": round(sum(precisions) / n, 4),
        "mrr": round(sum(rrs) / n, 4),
        "avg_latency_ms": round(sum(latencies_ms) / n, 3),
    }


def run_suite(provider: str):
    Config.EMBEDDING_PROVIDER = provider
    t0 = time.perf_counter()
    chunks = build_indexed_chunks(SAMPLE_PAGES, doc_id="eval_doc", chunk_size=450, overlap=80, use_cache=True)
    idx_ms = (time.perf_counter() - t0) * 1000.0
    print(f"\n=== Provider: {provider} (active={chunks[0]['embedding_model']}, chunks={len(chunks)}, index_ms={idx_ms:.2f}) ===")
    for k in (1, 2, 3):
        print(f"Top-K={k}:")
        for mode in ("bm25", "semantic", "hybrid"):
            print(" ", evaluate_mode(chunks, mode=mode, k=k))


def main():
    if os.path.exists(tmp_db):
        os.remove(tmp_db)
    db.init_db()
    run_suite("sentence_transformers")
    run_suite("char_ngram")
    if os.path.exists(tmp_db):
        os.remove(tmp_db)


if __name__ == "__main__":
    main()
