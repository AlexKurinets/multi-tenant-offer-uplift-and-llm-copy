"""Persistent holdout arms and the weekly exploration draw, both by salted hash so they are reproducible.

A member's arm depends only on the brand's salt, the member key and the year's label, so it survives restarts,
backfills and model changes, and nobody can move a member between arms by hand. Exploration is a separate hash
per week, so whether a decision was randomized, and which offer it drew, can be recomputed in an audit.
"""
from __future__ import annotations

import hashlib

from ..params import EXPLORATION_SHARE, NO_OFFER_ARM_SHARE, RULES_ARM_SHARE

BUCKETS = 10_000


def bucket(salt: str, *parts: str) -> int:
    h = hashlib.sha256(":".join((salt, *parts)).encode()).hexdigest()
    return int(h[:15], 16) % BUCKETS


def assign_arm(salt: str, member_key: str, label: str) -> str:
    b = bucket(salt, member_key, label)
    if b < RULES_ARM_SHARE * BUCKETS:
        return "rules"
    if b < (RULES_ARM_SHARE + NO_OFFER_ARM_SHARE) * BUCKETS:
        return "no_offer"
    return "ml"


def is_explored(salt: str, member_key: str, week: int) -> bool:
    return bucket(salt, member_key, f"explore:{week}") < EXPLORATION_SHARE * BUCKETS


def explore_pick(salt: str, member_key: str, week: int, n_options: int) -> int:
    """Uniform pick among n_options (option 0 is no offer); the propensity is 1 / n_options."""
    h = hashlib.sha256(f"{salt}:{member_key}:explore-pick:{week}".encode()).hexdigest()
    return int(h[:15], 16) % n_options
