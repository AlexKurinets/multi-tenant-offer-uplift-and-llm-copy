"""Copy-side seeding: brand documents with embeddings, the 600 marketer-labelled drafts, the 400-brief golden set.

The labelled drafts are synthetic. Each one is composed with a random mix of the problems marketers flag
(urgency, a second call to action, an avoided word, a vague headline, padding, a line lifted from an old
campaign) and the marketer's labels follow those problems with some disagreement. Whether a line is lifted
from an old campaign is visible to a marketer but not to the heuristic judge, which is why "would you send it"
does not calibrate.
"""
from __future__ import annotations

from datetime import timedelta

import numpy as np
import psycopg

from ..params import CALIBRATION_SET_SIZE, WEEK0
from ..world import SPEC_BY_SLUG
from .docs import brand_documents, chunk
from .embed import HashingEmbedder, to_pgvector
from .golden import build_golden_set
from .providers import CopyRequest, compose

FLAG_RATES = {"urgency": 0.15, "extra_cta": 0.15, "off_voice": 0.20, "vague": 0.15, "verbose": 0.35, "stale": 0.30}
LABEL_NOISE = {"on_voice": 0.08, "offer_clarity": 0.06, "one_cta": 0.05, "no_pressure": 0.05, "would_send": 0.10}


def seed_docs(conn: psycopg.Connection) -> int:
    emb = HashingEmbedder()
    n = 0
    for b in conn.execute("SELECT id, slug FROM brands ORDER BY id").fetchall():
        for kind, title, body in brand_documents(SPEC_BY_SLUG[b["slug"]]):
            doc_id = conn.execute("INSERT INTO brand_docs (brand_id, kind, title, body) VALUES (%s, %s, %s, %s) RETURNING id",
                                  (b["id"], kind, title, body)).fetchone()["id"]
            for i, text in enumerate(chunk(body)):
                conn.execute(
                    """INSERT INTO doc_chunks (brand_id, doc_id, chunk_index, kind, text, embedding)
                       VALUES (%s, %s, %s, %s, %s, %s::vector)""", (b["id"], doc_id, i, kind, text, to_pgvector(emb.embed(text))))
                n += 1
    return n


def seed_labels(conn: psycopg.Connection, seed: int) -> int:
    rng = np.random.default_rng([seed, 600])
    brands = conn.execute("SELECT id, slug, name, voice FROM brands ORDER BY id").fetchall()
    rows = []
    for i in range(CALIBRATION_SET_SIZE):
        b = brands[i % len(brands)]
        offers = conn.execute("SELECT * FROM offers WHERE brand_id = %s ORDER BY id", (b["id"],)).fetchall()
        o = offers[rng.integers(len(offers))]
        flags = {f for f, p in FLAG_RATES.items() if rng.random() < p}
        req = CopyRequest(key=f"label-{i}", brand_slug=b["slug"], brand_name=b["name"], voice=b["voice"], offer=o,
                          audience="all members", channels=["push", "email", "sms"],
                          expiry=WEEK0 + timedelta(days=6 + i % 30), notes="", context=[], prompt_version="copy-v3")
        payload = compose(req, flags, set())
        truth = {"on_voice": "off_voice" not in flags, "offer_clarity": "vague" not in flags,
                 "one_cta": "extra_cta" not in flags, "no_pressure": "urgency" not in flags}
        truth["would_send"] = all(truth.values()) and "stale" not in flags
        labels = {c: bool(v) != bool(rng.random() < LABEL_NOISE[c]) for c, v in truth.items()}
        rows.append((b["id"], o["id"], payload, labels))
    from psycopg.types.json import Jsonb
    for bid, oid, payload, labels in rows:
        conn.execute("INSERT INTO judge_labels (brand_id, offer_id, payload, labels) VALUES (%s, %s, %s, %s)",
                     (bid, oid, Jsonb(payload), Jsonb(labels)))
    return len(rows)


def seed_copy(conn: psycopg.Connection, seed_value: int) -> dict:
    return {"chunks": seed_docs(conn), "labels": seed_labels(conn, seed_value), "golden": build_golden_set(conn)}
