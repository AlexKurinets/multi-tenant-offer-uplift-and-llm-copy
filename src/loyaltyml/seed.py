"""Seed the synthetic platform and replay it week by week through the same pipeline the CLI runs.

Timeline (week 0 = 2026-06-01):
  FIRST_WEEK .. RULES_START-1     warm-up history, everyone on the rules
  RULES_START .. PROGRAM_START-1  rules period; its redemptions train the naive ablation model
  PROGRAM_START                   holdouts assigned, 10% exploration on, budgets set from the rules period
  READOUT_START onward            weekly retrain and gate; a brand goes live at its first promotion
  ... until every brand has READOUT_WEEKS weeks live, or MAX_WEEK
"""
from __future__ import annotations

import hashlib
import json
import time
from typing import Callable

import numpy as np
import psycopg

from . import db
from .decisioning.pipeline import run_week
from .params import (BUDGET_SHARE_OF_RULES, FIRST_WEEK, LAST_WEEK, MAX_WEEK, PROGRAM_START, READOUT_WEEKS,
                     RULES_START)
from .sim.feed import BrandSim
from .sim.response import draw_sensitivity
from .world import BRANDS, BrandSpec, members_for


def brand_salt(slug: str) -> str:
    return hashlib.sha256(f"salt-v1:{slug}".encode()).hexdigest()[:16]


def member_key(salt: str, loyalty_id: str) -> str:
    return hashlib.sha256(f"{salt}:{loyalty_id}".encode()).hexdigest()[:24]


def insert_brand(conn: psycopg.Connection, spec: BrandSpec, world: str, seed: int) -> int:
    salt = brand_salt(spec.slug)
    voice = {"short": spec.short, "tone": spec.tone, "signature": list(spec.signature), "cta": spec.cta,
             "avoid": list(spec.avoid), "banned": list(spec.banned), "max_exclaims": spec.max_exclaims}
    bid = conn.execute(
        """INSERT INTO brands (slug, name, vertical, salt, messaging_platform, voice) VALUES (%s, %s, %s, %s, %s, %s)
           RETURNING id""", (spec.slug, spec.name, spec.vertical, salt, spec.platform, json.dumps(voice))).fetchone()["id"]
    for o in spec.offers:
        conn.execute(
            """INSERT INTO offers (brand_id, code, title, value_phrase, offer_type, amount, percent, threshold, multiplier,
                                   items, exclusions, face_value, eligibility, rules_role)
               VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)""",
            (bid, o.code, o.title, o.value_phrase, o.offer_type, o.amount, o.percent, o.threshold, o.multiplier,
             list(o.items), o.exclusions, o.face_value, json.dumps(o.eligibility), o.rules_role))
    for name, price, active in spec.catalog:
        conn.execute("INSERT INTO catalog_items (brand_id, name, price, active) VALUES (%s, %s, %s, %s)",
                     (bid, name, price, active))

    n = members_for(spec, world)
    rng = np.random.default_rng([seed, bid])
    base_rate = rng.lognormal(np.log(spec.rate_median), spec.rate_sigma, n)
    margin = rng.lognormal(np.log(spec.margin_median), spec.margin_sigma, n)
    sens = draw_sensitivity(rng, base_rate, spec.rate_median)
    app = rng.random(n) < 0.55
    email = rng.random(n) < 0.60
    morning = rng.beta(2.5 if spec.vertical == "coffee" else 1.5, 2.0, n)
    late = rng.random(n) < 0.15
    joined = np.where(late, rng.integers(FIRST_WEEK, LAST_WEEK + 1, n), rng.integers(FIRST_WEEK - 120, FIRST_WEEK, n))
    keys = [member_key(salt, f"{spec.slug}-{i:07d}") for i in range(n)]
    db.copy_rows(conn, "members", ["brand_id", "member_key", "joined_week", "app_user", "email_engaged", "morning_share"],
                 ((bid, keys[i], int(joined[i]), bool(app[i]), bool(email[i]), float(morning[i])) for i in range(n)))
    ids = [r["id"] for r in conn.execute("SELECT id FROM members WHERE brand_id = %s ORDER BY id", (bid,)).fetchall()]
    db.copy_rows(conn, "sim.member_traits", ["member_id", "brand_id", "base_rate", "margin_per_visit", "sensitivity"],
                 ((ids[i], bid, float(base_rate[i]), float(margin[i]), float(sens[i])) for i in range(n)))
    return bid


def set_budgets(conn: psycopg.Connection) -> dict[str, float]:
    """Each brand's weekly discount budget per ML-arm member: a share of what its rules spent per member-week."""
    out = {}
    for b in conn.execute("SELECT id, slug FROM brands ORDER BY id").fetchall():
        spend = conn.execute(
            """SELECT avg(discount)::float AS d FROM member_weeks
                WHERE brand_id = %s AND week BETWEEN %s AND %s""", (b["id"], RULES_START, PROGRAM_START - 1)).fetchone()["d"]
        budget = round(BUDGET_SHARE_OF_RULES * spend, 4)
        conn.execute("UPDATE brands SET budget_per_member = %s WHERE id = %s", (budget, b["id"]))
        out[b["slug"]] = budget
    return out


def go_live_weeks(conn: psycopg.Connection) -> dict[int, int | None]:
    rows = conn.execute("SELECT b.id, min(g.week) FILTER (WHERE g.promoted) AS w FROM brands b "
                        "LEFT JOIN gate_runs g ON g.brand_id = b.id GROUP BY b.id").fetchall()
    return {r["id"]: r["w"] for r in rows}


def replay(conn: psycopg.Connection, from_week: int, to_week: int | None = None,
           log: Callable[[str], None] = print) -> int:
    """Replay weeks from_week onward. With to_week None, stop once every brand has READOUT_WEEKS weeks live
    (or at MAX_WEEK); returns the last week replayed."""
    brand_ids = [r["id"] for r in conn.execute("SELECT id FROM brands ORDER BY id").fetchall()]
    sims = {b: BrandSim.load(conn, b) for b in brand_ids}
    week = from_week - 1
    while True:
        week += 1
        if to_week is not None and week > to_week:
            return week - 1
        t0 = time.time()
        if week == PROGRAM_START:
            log(f"budgets set from the rules period: {set_budgets(conn)}")
        for b in brand_ids:
            res = run_week(conn, b, week)
            sims[b].simulate_week(conn, week)
            g = res.get("gate")
            if g:
                log(f"  brand {b} week {week:+d}: gate {g['candidate']} vs {g['incumbent']} diff {g['diff']:+.3f} "
                    f"[{g['ci_low']:+.3f}, {g['ci_high']:+.3f}] {'PROMOTED' if g['promoted'] else 'held back'}")
        log(f"week {week:+d} done in {time.time() - t0:.1f}s")
        if to_week is None and week >= LAST_WEEK:
            live = go_live_weeks(conn)
            if week >= MAX_WEEK or all(w is not None and w + READOUT_WEEKS - 1 <= week for w in live.values()):
                log(f"go-live weeks: { {b: w for b, w in live.items()} }")
                return week


def seed(conn: psycopg.Connection, world: str = "full", through_week: int | None = None, seed_value: int = 20260601,
         log: Callable[[str], None] = print) -> dict:
    from .copywriting.seeding import seed_copy  # copy-side seeding: docs, embeddings, labels, golden set

    db.reset(conn)
    for spec in BRANDS:
        insert_brand(conn, spec, world, seed_value)
    seed_copy(conn, seed_value)
    last = replay(conn, FIRST_WEEK, through_week, log)
    return {"world": world, "last_week": last, "go_live_weeks": {str(k): v for k, v in go_live_weeks(conn).items()}}
