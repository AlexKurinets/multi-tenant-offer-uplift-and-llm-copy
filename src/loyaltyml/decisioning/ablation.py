"""Why the first model failed: a redemption model trained on historical rules decisions, against the uplift model.

Four policies decide the same week for the same ML-arm members under the same discount budget (the rules have
no budget, as before): the business-as-usual rules, the naive redemption model, the live uplift model, and an
oracle that knows the true response. Each is scored two ways: against the simulator's ground truth, which no
production system has, and with the doubly robust estimator on the exploration logs, which is what production
had. The naive model sends offers to the members most likely to redeem, who are the members who would have
visited anyway.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import psycopg

from .. import db
from ..params import OUTCOME_WEEKS, PROGRAM_START, RULES_START, holdout_label
from ..sim.feed import BrandSim
from .features import FEATURES, load_offers, member_features
from .models import UpliftModel, train_naive, train_uplift
from .ope import dr_contributions
from .pipeline import brand_row, explored_rows, face_vector, live_model, offer_codes, policy_choice, save_model
from .policies import allocate, eligibility_matrix, rules_policy


def naive_training_rows(conn: psycopg.Connection, offers: list[dict]) -> pd.DataFrame:
    """Rules-period decisions (no randomization) with the offer-week redemption flag."""
    index = {o["id"]: k + 1 for k, o in enumerate(offers)}
    frames = []
    for week in range(RULES_START, PROGRAM_START - OUTCOME_WEEKS + 1):
        f = member_features(conn, week)
        d = conn.execute(
            """SELECT d.member_id, d.offer_id, coalesce(mw.redeemed, false) AS redeemed
                 FROM decisions d LEFT JOIN member_weeks mw ON mw.member_id = d.member_id AND mw.week = d.week
                WHERE d.week = %s""", (week,)).fetchall()
        dd = pd.DataFrame(d).set_index("member_id")
        f = f.join(dd, how="inner")
        f["option"] = [index.get(x, 0) if x else 0 for x in f["offer_id"]]
        frames.append(f[[*FEATURES, "option", "redeemed"]])
    return pd.concat(frames, ignore_index=True)


def naive_model(conn: psycopg.Connection, offers: list[dict]) -> UpliftModel:
    r = conn.execute("SELECT * FROM models WHERE kind = 'naive' ORDER BY id DESC LIMIT 1").fetchone()
    if r:
        return UpliftModel.from_row(r)
    m = train_naive(naive_training_rows(conn, offers), offer_codes(offers), "naive-redemption", PROGRAM_START)
    save_model(conn, m, "rejected")
    return m


def naive_policy(model: UpliftModel, X: pd.DataFrame, offers: list[dict], eligible: np.ndarray, budget: float) -> np.ndarray:
    """Each member's most-likely-redeemed offer, members ranked by that probability until the budget is spent."""
    p = model.predict_redeem(X)
    p[:, 0] = -1.0
    p = np.where(eligible, p, -1.0)
    best = np.argmax(p, axis=1)
    rows = np.arange(len(X))
    cost = p[rows, best].clip(0) * face_vector(offers)[best]
    order = np.argsort(-p[rows, best], kind="stable")
    choice = np.zeros(len(X), dtype=int)
    spent = 0.0
    for i in order:
        if spent + cost[i] > budget:
            break
        choice[i] = best[i]
        spent += cost[i]
    return choice


def run_ablation(conn: psycopg.Connection, brand_id: int, week: int | None = None) -> dict:
    """Decide week `week` (default: the week after the last one replayed) four ways and score each."""
    sim = BrandSim.load(conn, brand_id)
    if week is None:
        week = conn.execute("SELECT max(week) + 1 AS w FROM member_weeks WHERE brand_id = %s", (brand_id,)).fetchone()["w"]
    with db.tenant(conn, brand_id):
        brand = brand_row(conn)
        offers = load_offers(conn)
        feats = member_features(conn, week)
        arms = {r["member_id"]: r["arm"] for r in conn.execute(
            "SELECT member_id, arm FROM holdout_assignments WHERE label = %s", (holdout_label(week),)).fetchall()}
        feats = feats[[arms.get(m) == "ml" for m in feats.index]]
        elig = eligibility_matrix(feats, offers)
        budget = float(brand["budget_per_member"]) * len(feats)
        uplift = live_model(conn)
        uplift_source = "live model"
        if uplift is None:   # nothing promoted yet: fit one on every matured exploration row, for comparison only
            uplift = train_uplift(explored_rows(conn, offers, PROGRAM_START, week - OUTCOME_WEEKS), offer_codes(offers),
                                  "uplift-ablation", week)
            uplift_source = "fitted for the ablation; no model has been promoted"
        naive = naive_model(conn, offers)
        # exploration rows the live model never trained on or was selected on
        start = max(PROGRAM_START, uplift.trained_week - OUTCOME_WEEKS + 1)
        ev = explored_rows(conn, offers, start, week - OUTCOME_WEEKS)
    truth = sim.effects(feats.index.to_numpy())
    choices = {
        "rules": rules_policy(feats, offers, elig),
        "naive_redemption_model": naive_policy(naive, feats, offers, elig, budget),
        "uplift_model": policy_choice(uplift, feats, offers, elig, budget)[0],
        "oracle": allocate(truth["incremental"], truth["cost"], elig, budget)[0],
    }
    rows = np.arange(len(feats))
    base = float(truth["base_margin_week"].mean())
    out = {"brand": brand["slug"], "week": week, "members": len(feats), "budget_per_member": float(brand["budget_per_member"]),
           "base_margin_per_member_week": base, "uplift_model": f"{uplift.version} ({uplift_source})",
           "dr_rows": len(ev), "policies": {}}
    ev_choice, q = {}, None
    if len(ev) >= 200:
        ev_elig = eligibility_matrix(ev, offers)
        q = uplift.predict_margin(ev)
        ev_budget = float(brand["budget_per_member"]) * len(ev)
        ev_choice = {
            "rules": rules_policy(ev, offers, ev_elig),
            "naive_redemption_model": naive_policy(naive, ev, offers, ev_elig, ev_budget),
            "uplift_model": policy_choice(uplift, ev, offers, ev_elig, ev_budget)[0],
        }
        a, p, r = ev["option"].to_numpy(), ev["propensity"].to_numpy(), ev["outcome"].to_numpy()
    for name, ch in choices.items():
        incr = truth["incremental"][rows, ch]
        res = {"true_incremental_margin_per_member_week": float(incr.mean()),
               "true_redemption_rate": float(truth["redemption"][rows, ch].mean()),
               "true_discount_cost_per_member_week": float(truth["cost"][rows, ch].mean()),
               "share_offered": float((ch > 0).mean())}
        if name in ev_choice:
            res["dr_value_28d"] = float(dr_contributions(q, a, p, r, ev_choice[name]).mean())
        out["policies"][name] = res
    rules_incr = out["policies"]["rules"]["true_incremental_margin_per_member_week"]
    rules_red = out["policies"]["rules"]["true_redemption_rate"]
    for name, res in out["policies"].items():
        res["margin_vs_rules_pct_of_base"] = (res["true_incremental_margin_per_member_week"] - rules_incr) / base
        res["redemption_vs_rules"] = res["true_redemption_rate"] / rules_red - 1.0 if rules_red else None
    return out
