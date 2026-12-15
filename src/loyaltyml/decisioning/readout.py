"""Holdout readout: ML arm against the rules arm (and both against no offers), CUPED-adjusted.

The window is the 12 weeks from the brand's go-live, its first promoted model (before that the ML arm ran the
rules plus exploration). A brand with no promoted model is read over weeks 0-11 and says so.
Outcome per member: gross margin net of discounts summed over the readout window. CUPED subtracts
theta * (pre - mean(pre)) from each member's outcome, where pre is the member's margin over the 8 weeks before
holdouts were assigned and theta = cov(outcome, pre) / var(pre). Arms were assigned at random, so the expected
difference is unchanged while the member-to-member variance that pre-period spend explains drops out. The 95%
interval comes from resampling members within each arm. Only members with a full pre-period are counted.
"""
from __future__ import annotations

import json

import numpy as np
import psycopg

from ..params import (OUTCOME_WEEKS, PRE_PERIOD_WEEKS, PROGRAM_START, READOUT_BOOTSTRAP, READOUT_CI, READOUT_START,
                      READOUT_WEEKS, holdout_label)
from .features import load_offers
from .ope import dr_contributions
from .pipeline import brand_row, explored_rows, live_model, policy_choice
from .policies import eligibility_matrix


def _boot_ratio(a: np.ndarray, b: np.ndarray, n_boot: int, ci: float, seed: int) -> tuple[float, float]:
    """Percentile interval of mean(a)/mean(b) - 1, resampling each arm independently."""
    rng = np.random.default_rng(seed)
    out = np.empty(n_boot)
    for s in range(0, n_boot, 50):
        m = min(50, n_boot - s)
        ma = a[rng.integers(0, len(a), size=(m, len(a)))].mean(axis=1)
        mb = b[rng.integers(0, len(b), size=(m, len(b)))].mean(axis=1)
        out[s:s + m] = ma / mb - 1.0
    alpha = (1.0 - ci) / 2.0
    return float(np.quantile(out, alpha)), float(np.quantile(out, 1.0 - alpha))


def cuped(y: np.ndarray, x: np.ndarray) -> tuple[np.ndarray, float]:
    vx = float(np.var(x))
    theta = float(np.cov(y, x, bias=True)[0, 1] / vx) if vx > 0 else 0.0
    return y - theta * (x - x.mean()), theta


def compare(y_a: np.ndarray, y_b: np.ndarray, seed: int, n_boot: int = READOUT_BOOTSTRAP) -> dict:
    lo, hi = _boot_ratio(y_a, y_b, n_boot, READOUT_CI, seed)
    return {"lift": float(y_a.mean() / y_b.mean() - 1.0), "ci_low": lo, "ci_high": hi,
            "mean_a": float(y_a.mean()), "mean_b": float(y_b.mean())}


MEMBER_SQL = """
SELECT h.member_id, h.arm,
       coalesce(sum(mw.margin - mw.discount) FILTER (WHERE mw.week BETWEEN %(w0)s AND %(w1)s), 0)::float AS y,
       coalesce(sum(mw.margin - mw.discount) FILTER (WHERE mw.week BETWEEN %(p0)s AND %(p1)s), 0)::float AS x,
       coalesce(sum(mw.discount) FILTER (WHERE mw.week BETWEEN %(w0)s AND %(w1)s), 0)::float AS discount,
       coalesce(sum(mw.redeemed::int) FILTER (WHERE mw.week BETWEEN %(w0)s AND %(w1)s), 0)::float AS redemptions,
       coalesce(sum(mw.visits) FILTER (WHERE mw.week BETWEEN %(w0)s AND %(w1)s), 0)::float AS visits
  FROM holdout_assignments h
  JOIN members m ON m.id = h.member_id
  LEFT JOIN member_weeks mw ON mw.member_id = h.member_id AND mw.week BETWEEN %(p0)s AND %(w1)s
 WHERE h.label = %(label)s AND m.joined_week <= %(p0)s
 GROUP BY h.member_id, h.arm
"""

SEGMENT_SQL = """
SELECT d.rules_offer_id, d.arm, count(*) AS n, avg(mw.visits)::float AS mean_visits,
       var_samp(mw.visits)::float AS var_visits
  FROM decisions d JOIN member_weeks mw ON mw.member_id = d.member_id AND mw.week = d.week
 WHERE d.arm IN ('rules', 'no_offer') AND d.week BETWEEN %s AND %s
 GROUP BY d.rules_offer_id, d.arm
"""


def readout_window(conn: psycopg.Connection, as_of_week: int | None = None) -> dict:
    last = conn.execute("SELECT max(week) AS w FROM member_weeks").fetchone()["w"]
    if as_of_week is not None:
        last = min(last, as_of_week)
    go = conn.execute("SELECT min(week) AS w FROM gate_runs WHERE promoted AND week <= %s", (last,)).fetchone()["w"]
    start = go if go is not None else READOUT_START
    end = min(start + READOUT_WEEKS - 1, last)
    return {"go_live_week": go, "start": start, "end": end, "weeks": end - start + 1,
            "complete": end - start + 1 == READOUT_WEEKS, "model_live": go is not None}


def readout(conn: psycopg.Connection, as_of_week: int | None = None, save: bool = True) -> dict:
    """Run inside a tenant transaction."""
    brand = brand_row(conn)
    win = readout_window(conn, as_of_week)
    w0, w1 = win["start"], win["end"]
    p0, p1 = PROGRAM_START - PRE_PERIOD_WEEKS, PROGRAM_START - 1
    rows = conn.execute(MEMBER_SQL, {"w0": w0, "w1": w1, "p0": p0, "p1": p1,
                                     "label": holdout_label(w0)}).fetchall()
    arm = np.array([r["arm"] for r in rows])
    y = np.array([r["y"] for r in rows])
    x = np.array([r["x"] for r in rows])
    y_adj, theta = cuped(y, x)
    weeks = win["weeks"]
    seed = brand["id"] * 7919 + w1
    ml, ru, no = arm == "ml", arm == "rules", arm == "no_offer"

    def col(name: str) -> np.ndarray:
        return np.array([r[name] for r in rows])

    disc, red, vis = col("discount"), col("redemptions"), col("visits")
    margin_cuped = compare(y_adj[ml], y_adj[ru], seed)
    margin_raw = compare(y[ml], y[ru], seed + 1)
    out = {
        "brand": brand["slug"], "window": win, "window_weeks": weeks,
        "pre_period": [p0, p1], "members": {"ml": int(ml.sum()), "rules": int(ru.sum()), "no_offer": int(no.sum())},
        "theta": theta,
        "margin_per_member": {"ml": float(y[ml].mean()), "rules": float(y[ru].mean()), "no_offer": float(y[no].mean())},
        "ml_vs_rules": {
            "margin_cuped": margin_cuped,
            "margin_unadjusted": margin_raw,
            "discount_cost": compare(disc[ml], disc[ru], seed + 2),
            "redemptions": compare(red[ml], red[ru], seed + 3),
            "visits": compare(vis[ml], vis[ru], seed + 4),
        },
        "vs_no_offer": {"ml": compare(y_adj[ml], y_adj[no], seed + 5), "rules": compare(y_adj[ru], y_adj[no], seed + 6)},
        "ci_width_cuped": margin_cuped["ci_high"] - margin_cuped["ci_low"],
        "ci_width_unadjusted": margin_raw["ci_high"] - margin_raw["ci_low"],
    }
    out["rules_offers_without_lift"] = rules_segments(conn, w0, w1)
    out["dr_check"] = dr_check(conn, brand, w0, w1, float(y[ru].mean()) / weeks)
    if save:
        conn.execute("INSERT INTO readouts (brand_id, as_of_week, payload) VALUES (app_brand(), %s, %s)",
                     (w1, json.dumps(out)))
    return out


def rules_segments(conn: psycopg.Connection, w0: int, w1: int) -> dict:
    """Which rules offers moved visits at all: rules arm against the no-offer arm, by the segment the rules picked.

    The rules choice is logged for every member, including the no-offer arm, so each segment has a like-for-like
    comparison group. A segment whose 95% interval for extra visits includes zero sent offers to members who
    visited just as often without them.
    """
    offers = {o["id"]: o["code"] for o in load_offers(conn)}
    rows = conn.execute(SEGMENT_SQL, (w0, w1)).fetchall()
    seg: dict = {}
    for r in rows:
        seg.setdefault(r["rules_offer_id"], {})[r["arm"]] = r
    total, without = 0, 0
    detail = {}
    for oid, d in seg.items():
        if "rules" not in d or "no_offer" not in d:
            continue
        a, b = d["rules"], d["no_offer"]
        diff = a["mean_visits"] - b["mean_visits"]
        se = np.sqrt((a["var_visits"] or 0) / a["n"] + (b["var_visits"] or 0) / max(b["n"], 1))
        lo = diff - 1.96 * se
        lifted = lo > 0
        total += a["n"]
        without += 0 if lifted else a["n"]
        detail[offers.get(oid, str(oid))] = {"extra_visits_per_week": float(diff), "ci_low": float(lo),
                                             "offers_sent": int(a["n"]), "detectable_lift": bool(lifted)}
    return {"share_of_rules_offers_without_detectable_lift": without / total if total else None, "segments": detail}


def dr_check(conn: psycopg.Connection, brand: dict, w0: int, w1: int, rules_margin_per_week: float) -> dict | None:
    """Doubly robust estimate of the live policy's lift over the rules, from exploration rows alone.

    The DR difference is in dollars per decision over 28 days; one decision a week means it is also dollars per
    member-week of policy, which is what the holdout measures, so both are stated against the rules arm's weekly
    margin per member.
    """
    model = live_model(conn)
    if model is None:
        return None
    offers = load_offers(conn)
    # rows after the gate's own evaluation weeks, so the check is not scored on the rows that picked the model
    last = conn.execute("SELECT max(week) AS w FROM member_weeks").fetchone()["w"]
    ev = explored_rows(conn, offers, max(w0, model.trained_week - OUTCOME_WEEKS + 1), min(w1, last - OUTCOME_WEEKS + 1))
    if len(ev) < 200:
        return None
    elig = eligibility_matrix(ev, offers)
    budget = float(brand["budget_per_member"]) * len(ev)
    m_choice = policy_choice(model, ev, offers, elig, budget)[0]
    r_choice = policy_choice(None, ev, offers, elig, budget)[0]
    q = model.predict_margin(ev)
    a, p, r = ev["option"].to_numpy(), ev["propensity"].to_numpy(), ev["outcome"].to_numpy()
    diff = float((dr_contributions(q, a, p, r, m_choice) - dr_contributions(q, a, p, r, r_choice)).mean())
    return {"model": model.version, "n_rows": len(ev), "dr_diff_per_member_week": diff,
            "dr_lift_vs_rules": diff / rules_margin_per_week if rules_margin_per_week else None}
