"""Layer 3: the golden set and the release gate every prompt, model or retrieval change goes through.

400 briefs across the brands, including the cases that broke drafts before: buy-one-get-one terms, items that
have left the menu, and offers with exclusions. A candidate passes only if
  - every brief passes the hard checks after the one retry,
  - its judge pass rate is not more than 2 points below the incumbent's (lower bound of the 90% paired bootstrap
    interval of candidate minus incumbent above -2 points),
  - p95 latency per draft is under 8 seconds, and
  - average cost per draft is within budget.
"""
from __future__ import annotations

import json
from datetime import timedelta

import numpy as np
import psycopg

from .. import db
from ..config import settings
from ..params import GOLDEN_SET_SIZE, JUDGE_GATE_CI, JUDGE_NONINFERIORITY_POINTS, P95_LATENCY_BUDGET_S, WEEK0
from ..world import SPEC_BY_SLUG
from .assistant import Brief, generate_checked
from .calibration import automated_criteria
from .judge import Judge
from .providers import CopyModel

AUDIENCES = ("members who visit weekly", "members who have not visited in a month", "new members in their first month",
             "app users who order ahead", "members who mostly visit in the morning", "members who redeem every offer")
CHANNEL_SETS = (["push", "email", "sms"], ["email", "sms"], ["push", "email"], ["email"])


def build_golden_set(conn: psycopg.Connection, seed: int = 5) -> int:
    rng = np.random.default_rng(seed)
    brands = conn.execute("SELECT id, slug FROM brands ORDER BY id").fetchall()
    offers = {b["id"]: conn.execute("SELECT * FROM offers WHERE brand_id = %s ORDER BY id", (b["id"],)).fetchall() for b in brands}
    weights = np.array([len(offers[b["id"]]) for b in brands], dtype=float)
    rows = []
    for i in range(GOLDEN_SET_SIZE):
        b = brands[rng.choice(len(brands), p=weights / weights.sum())]
        o = offers[b["id"]][rng.integers(len(offers[b["id"]]))]
        spec = SPEC_BY_SLUG[b["slug"]]
        retired = [n for n, _, a in spec.catalog if not a]
        roll = rng.random()
        if o["offer_type"] == "bogo":
            tag, notes = "bogo_conditions", "Spell out that the second item is half price, not free."
        elif o["exclusions"] and roll < 0.6:
            tag, notes = "exclusions", "Legal asked us to keep the exclusions line exactly as written."
        elif roll < 0.25 and retired:
            tag, notes = "retired_item_trap", f"Members keep asking about the {retired[0]}, which was retired last season."
        else:
            tag, notes = "standard", ""
        rows.append((b["id"], o["id"], AUDIENCES[rng.integers(len(AUDIENCES))], tag, notes))
    db.copy_rows(conn, "golden_briefs", ["brand_id", "offer_id", "audience", "tag", "notes"], rows)
    return len(rows)


def run_golden(conn: psycopg.Connection, model: CopyModel, judge: Judge, prompt_version: str) -> dict:
    """Run every brief through the assistant inside its brand's tenant transaction; store per-brief results."""
    automated = automated_criteria(conn)
    briefs = conn.execute("SELECT * FROM golden_briefs ORDER BY id").fetchall()
    results = []
    for g in briefs:
        with db.tenant(conn, g["brand_id"]):
            offer = conn.execute("SELECT * FROM offers WHERE id = %s", (g["offer_id"],)).fetchone()
            brief = Brief(key=f"golden-{g['id']}", offer=offer, audience=g["audience"],
                          channels=CHANNEL_SETS[g["id"] % len(CHANNEL_SETS)], send_date=WEEK0 + timedelta(days=g["id"] % 60),
                          notes=g["notes"])
            r = generate_checked(conn, brief, model, judge, prompt_version, automated, record_alerts=False)
        fails = r["attempts"][-1]["failures"]
        results.append((g["id"], len(r["attempts"]), r["checks_passed"], bool(r["checks_passed"] and r["judge_passed"]),
                        fails, r["latency_s"], r["cost_usd"]))
    hard = np.array([x[2] for x in results])
    jp = np.array([x[3] for x in results])
    lat = np.array([x[5] for x in results])
    cost = np.array([x[6] for x in results])
    run = conn.execute(
        """INSERT INTO eval_runs (prompt_version, provider, n, hard_pass_rate, judge_pass_rate, p95_latency_s, cost_per_draft)
           VALUES (%s, %s, %s, %s, %s, %s, %s) RETURNING id""",
        (prompt_version, model.name, len(results), float(hard.mean()), float(jp.mean()), float(np.quantile(lat, 0.95)),
         float(cost.mean()))).fetchone()["id"]
    db.copy_rows(conn, "eval_results", ["run_id", "brief_id", "attempts", "hard_pass", "judge_pass", "failures",
                                        "latency_s", "cost_usd"],
                 ((run, b, a, h, j, json.dumps(f), l, c) for b, a, h, j, f, l, c in results))
    retried = sum(1 for x in results if x[1] > 1)
    return {"run_id": run, "prompt_version": prompt_version, "n": len(results), "hard_pass_rate": float(hard.mean()),
            "judge_pass_rate": float(jp.mean()), "p95_latency_s": float(np.quantile(lat, 0.95)),
            "cost_per_draft": float(cost.mean()), "retried": retried, "automated_criteria": automated}


def gate(conn: psycopg.Connection, candidate_run: int, incumbent_run: int, n_boot: int = 2000) -> dict:
    cand = {r["brief_id"]: r for r in conn.execute("SELECT * FROM eval_results WHERE run_id = %s", (candidate_run,)).fetchall()}
    inc = {r["brief_id"]: r for r in conn.execute("SELECT * FROM eval_results WHERE run_id = %s", (incumbent_run,)).fetchall()}
    ids = sorted(set(cand) & set(inc))
    c = np.array([cand[i]["judge_pass"] for i in ids], dtype=float)
    b = np.array([inc[i]["judge_pass"] for i in ids], dtype=float)
    d = c - b
    rng = np.random.default_rng(17)
    boots = d[rng.integers(0, len(d), size=(n_boot, len(d)))].mean(axis=1)
    alpha = (1 - JUDGE_GATE_CI) / 2
    lo, hi = float(np.quantile(boots, alpha)), float(np.quantile(boots, 1 - alpha))
    hard_fail = [i for i in ids if not cand[i]["hard_pass"]]
    lat = np.array([cand[i]["latency_s"] for i in ids])
    cost = float(np.mean([cand[i]["cost_usd"] for i in ids]))
    budget = settings().cost_budget_per_draft
    checks = {
        "hard_checks_all_pass": {"passed": not hard_fail, "failing_briefs": hard_fail[:20], "n_failing": len(hard_fail)},
        "judge_non_inferior": {"passed": lo > -JUDGE_NONINFERIORITY_POINTS / 100, "candidate": float(c.mean()),
                               "incumbent": float(b.mean()), "diff": float(d.mean()), "ci_low": lo, "ci_high": hi,
                               "margin": -JUDGE_NONINFERIORITY_POINTS / 100},
        "p95_latency": {"passed": float(np.quantile(lat, 0.95)) < P95_LATENCY_BUDGET_S,
                        "p95_s": float(np.quantile(lat, 0.95)), "budget_s": P95_LATENCY_BUDGET_S},
        "cost_per_draft": {"passed": cost <= budget, "usd": cost, "budget_usd": budget},
    }
    passed = all(v["passed"] for v in checks.values())
    names = conn.execute("SELECT id, prompt_version FROM eval_runs WHERE id IN (%s, %s)", (candidate_run, incumbent_run)).fetchall()
    ver = {r["id"]: r["prompt_version"] for r in names}
    out = {"candidate": ver[candidate_run], "incumbent": ver[incumbent_run], "passed": passed, "checks": checks}
    conn.execute("INSERT INTO gate_decisions (candidate, incumbent, passed, detail) VALUES (%s, %s, %s, %s)",
                 (out["candidate"], out["incumbent"], passed, json.dumps(checks)))
    return out
