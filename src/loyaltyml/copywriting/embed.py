"""Embedding adapter. Production called a hosted embedding model; the default here is a deterministic hashing
embedder (word unigrams and bigrams into 256 signed buckets, L2-normalized) so retrieval runs offline and the
tests are reproducible."""
from __future__ import annotations

import hashlib
import re
from typing import Protocol

import numpy as np

DIM = 256
_WORD = re.compile(r"[a-z0-9']+")


class Embedder(Protocol):
    dim: int

    def embed(self, text: str) -> list[float]: ...


class HashingEmbedder:
    dim = DIM

    def embed(self, text: str) -> list[float]:
        words = _WORD.findall(text.lower())
        grams = words + [f"{a} {b}" for a, b in zip(words, words[1:])]
        v = np.zeros(DIM)
        for g in grams:
            h = hashlib.md5(g.encode()).digest()
            idx = int.from_bytes(h[:4], "little") % DIM
            v[idx] += 1.0 if h[4] & 1 else -1.0
        norm = np.linalg.norm(v)
        return (v / norm if norm else v).tolist()


def to_pgvector(v: list[float]) -> str:
    return "[" + ",".join(f"{x:.6f}" for x in v) + "]"
