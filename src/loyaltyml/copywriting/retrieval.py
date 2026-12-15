"""Hybrid retrieval over a brand's documents: pgvector cosine and Postgres full-text, fused by reciprocal rank.

Neither query filters by brand. Both run inside the tenant transaction, so row-level security on doc_chunks
decides what is visible, and a bug in this file cannot return another brand's voice guide or menu.
RRF scores each chunk sum(1 / (k + rank)) over the two lists with k = 60, which rewards chunks both methods
agree on without having to calibrate a cosine against a ts_rank.
"""
from __future__ import annotations

import psycopg

from ..params import RETRIEVAL_CANDIDATES, RETRIEVAL_TOP_K, RRF_K
from .embed import HashingEmbedder, to_pgvector

_EMB = HashingEmbedder()


def retrieve(conn: psycopg.Connection, query: str, top_k: int = RETRIEVAL_TOP_K) -> list[dict]:
    vec = to_pgvector(_EMB.embed(query))
    dense = conn.execute(
        "SELECT id, brand_id, kind, text FROM doc_chunks ORDER BY embedding <=> %s::vector LIMIT %s",
        (vec, RETRIEVAL_CANDIDATES)).fetchall()
    sparse = conn.execute(
        """SELECT id, brand_id, kind, text FROM doc_chunks, websearch_to_tsquery('english', %s) q
            WHERE tsv @@ q ORDER BY ts_rank_cd(tsv, q) DESC LIMIT %s""",
        (query, RETRIEVAL_CANDIDATES)).fetchall()
    scores: dict[int, float] = {}
    rows: dict[int, dict] = {}
    for ranked in (dense, sparse):
        for rank, r in enumerate(ranked, start=1):
            scores[r["id"]] = scores.get(r["id"], 0.0) + 1.0 / (RRF_K + rank)
            rows[r["id"]] = r
    best = sorted(scores, key=lambda i: (-scores[i], i))[:top_k]
    return [{**rows[i], "score": scores[i]} for i in best]


def brand_context(conn: psycopg.Connection, query: str) -> list[dict]:
    """The chunks a draft is grounded on: the top hybrid hits plus the voice guide and legal lines, always."""
    hits = retrieve(conn, query)
    fixed = conn.execute("SELECT id, brand_id, kind, text FROM doc_chunks WHERE kind IN ('voice_guide', 'legal') ORDER BY id").fetchall()
    seen = {h["id"] for h in hits}
    return hits + [{**f, "score": 0.0} for f in fixed if f["id"] not in seen]
