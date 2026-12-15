"""The weekly decisioning run for one brand: retrain and gate, decide, log, export.

Every step runs inside a tenant transaction (lml_app, app.brand_id set), so the run can only read and write
its own brand's rows. In production each step was a Dagster asset on a weekly schedule; here they are plain
functions the CLI and the replay call in order.
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd
import psycopg

from .. import db
from ..params import (GATE_BOOTSTRAP, GATE_CI, GATE_EVAL_WEEKS, OUTCOME_WEEKS, PROGRAM_START, READOUT_START,
                      holdout_label)
from .export import export_week
from .features import FEATURES, load_offers, member_features
from .holdout import assign_arm, explore_pick, is_explored
from .models import UpliftModel, train_uplift
from .ope import dr_contributions, paired_bootstrap
from .policies import allocate, eligibility_matrix, rules_policy


def face_vector(offers: list[dict]) -> np.ndarray:
    return np.array([0.0] + [float(o["face_value"]) for o in offers])


def offer_codes(offers: list[dict]) -> list[str]:
    return [o["code"] for o in offers]


def brand_row(conn: psycopg.Connection) -> dict:
    return conn.execute("SELECT * FROM brands WHERE id = app_brand()").fetchone()


def live_model(conn: psycopg.Connection, kind: str = "uplift") -> UpliftModel | None:
    r = conn.execute("SELECT * FROM models WHERE kind = %s AND status = 'live' ORDER BY id DESC LIMIT 1", (kind,)).fetchone()
    return UpliftModel.from_row(r) if r else None


def save_model(conn: psycopg.Connection, model: UpliftModel, status: str) -> None:
    r = model.to_row()
    conn.execute(
        """INSERT INTO models (brand_id, version, kind, trained_week, n_train_rows, offer_codes, features, margin_model,
                               redeem_model, status)
           VALUES (app_brand(), %(version)s, %(kind)s, %(trained_week)s, %(n_train_rows)s, %(offer_codes)s, %(features)s,
                   %(margin_model)s, %(redeem_model)s, %(status)s)
           ON CONFLICT (brand_id, version) DO UPDATE SET status = EXCLUDED.status""", {**r, "status": status})


def explored_rows(conn: psycopg.Connection, offers: list[dict], week_from: int, week_to: int) -> pd.DataFrame:
    """Explored decisions with matured 28-day outcomes: logged features, option, propensity, outcome, redeemed."""
    index = {o["id"]: k + 1 for k, o in enumerate(offers)}
    rows = conn.execute(
        """SELECT d.member_id, d.week, d.offer_id, d.propensity, d.features,
                  sum(mw.margin - mw.discount)::float AS outcome,
                  coalesce(bool_or(mw.redeemed) FILTER (WHERE mw.week = d.week), false) AS redeemed
             FROM decisions d
             JOIN member_weeks mw ON mw.member_id = d.member_id AND mw.week BETWEEN d.week AND d.week + %s
            WHERE d.explored AND d.week BETWEEN %s AND %s
            GROUP BY d.member_id, d.week, d.offer_id, d.propensity, d.features""",
        (OUTCOME_WEEKS - 1, week_from, week_to)).fetchall()
    if not rows:
        return pd.DataFrame(columns=["member_id", "week", "option", "propensity", "outcome", "redeemed", *FEATURES])
    feats = np.array([r["features"] for r in rows], dtype=float)
    df = pd.DataFrame(feats, columns=FEATURES)
    df["member_id"] = [r["member_id"] for r in rows]
    df["week"] = [r["week"] for r in rows]
    df["option"] = [index.get(r["offer_id"], 0) if r["offer_id"] else 0 for r in rows]
    df["propensity"] = [r["propensity"] for r in rows]
    df["outcome"] = [r["outcome"] for r in rows]
    df["redeemed"] = [bool(r["redeemed"]) for r in rows]
    return df.sort_values(["week", "member_id"]).reset_index(drop=True)


def policy_choice(model: UpliftModel | None, X: pd.DataFrame, offers: list[dict], eligible: np.ndarray,
                  budget: float) -> tuple[np.ndarray, np.ndarray, np.ndarray, float, float]:
    """Choice per row under a model (or the rules when model is None), with predicted incr and cost."""
    n = len(X)
    if model is None:
        ch = rules_policy(X, offers, eligible)
        return ch, np.full(n, np.nan), np.full(n, np.nan), 0.0, float("nan")
    incr, cost = model.incr_cost(X, face_vector(offers))
    ch, lam, spend = allocate(incr, cost, eligible, budget)
    rows = np.arange(n)
    return ch, incr[rows, ch], cost[rows, ch], lam, spend


def gate_candidate(conn: psycopg.Connection, brand: dict, week: int) -> dict | None:
    """Train this week's candidate; replace the live model only if the candidate beats it off-policy.

    Decisions up to week - OUTCOME_WEEKS have a full 28-day outcome. The most recent GATE_EVAL_WEEKS of those
    are held out; the candidate trains on everything explored before them. Both policies are scored on the
    held-out rows with the doubly robust estimator, and a candidate replaces the live model only if the lower
    bound of the 90% bootstrap interval of (candidate - incumbent) is above zero.

    The first model for a brand is a launch, not a replacement: its incumbent is the rules, and it goes live
    unless the off-policy estimate shows it is worse than the rules (upper bound below zero). Whether the launch
    pays is what the holdout readout measures, against the rules arm, over the following 12 weeks.
    """
    offers = load_offers(conn)
    matured = week - OUTCOME_WEEKS
    eval_from = matured - GATE_EVAL_WEEKS + 1
    train = explored_rows(conn, offers, PROGRAM_START, eval_from - 1)
    ev = explored_rows(conn, offers, eval_from, matured)
    if len(train) < 500 or len(ev) < 200:
        return None
    version = f"uplift-w{week:+03d}"
    cand = train_uplift(train, offer_codes(offers), version, week)
    inc = live_model(conn)
    elig = eligibility_matrix(ev, offers)
    budget = float(brand["budget_per_member"]) * len(ev)
    c_choice = policy_choice(cand, ev, offers, elig, budget)[0]
    i_choice = policy_choice(inc, ev, offers, elig, budget)[0]
    q = cand.predict_margin(ev)
    a = ev["option"].to_numpy()
    p = ev["propensity"].to_numpy()
    r = ev["outcome"].to_numpy()
    res = paired_bootstrap(dr_contributions(q, a, p, r, c_choice), dr_contributions(q, a, p, r, i_choice),
                           GATE_CI, GATE_BOOTSTRAP, seed=brand["id"] * 1000 + week)
    promoted = res.ci_low > 0 if inc is not None else res.ci_high > 0
    if promoted:
        conn.execute("UPDATE models SET status = 'retired' WHERE kind = 'uplift' AND status = 'live'")
    save_model(conn, cand, "live" if promoted else "rejected")
    out = {"week": week, "candidate": version, "incumbent": inc.version if inc else "rules",
           "rule": "replace: lower bound > 0" if inc else "launch: upper bound > 0", "n_eval_rows": res.n,
           "dr_candidate": res.value_a, "dr_incumbent": res.value_b, "diff": res.diff, "ci_low": res.ci_low,
           "ci_high": res.ci_high, "promoted": promoted, "n_train_rows": len(train)}
    conn.execute(
        """INSERT INTO gate_runs (brand_id, week, candidate_version, incumbent, n_eval_rows, dr_candidate, dr_incumbent,
                                  diff, ci_low, ci_high, promoted)
           VALUES (app_brand(), %(week)s, %(candidate)s, %(incumbent)s, %(n_eval_rows)s, %(dr_candidate)s,
                   %(dr_incumbent)s, %(diff)s, %(ci_low)s, %(ci_high)s, %(promoted)s)""", out)
    return out


def arms_for(conn: psycopg.Connection, brand: dict, feats: pd.DataFrame, week: int) -> np.ndarray:
    if week < PROGRAM_START:
        return np.full(len(feats), "pre_program", dtype=object)
    label = holdout_label(week)
    known = {r["member_id"]: r["arm"] for r in conn.execute(
        "SELECT member_id, arm FROM holdout_assignments WHERE label = %s", (label,)).fetchall()}
    arms, new_ids, new_arms = [], [], []
    for mid, key in zip(feats.index, feats["member_key"]):
        arm = known.get(mid)
        if arm is None:
            arm = assign_arm(brand["salt"], key, label)
            new_ids.append(int(mid))
            new_arms.append(arm)
        arms.append(arm)
    if new_ids:
        db.insert_arrays(conn, "holdout_assignments",
                         [("brand_id", "int"), ("member_id", "bigint"), ("label", "text"), ("arm", "text"),
                          ("assigned_week", "int")],
                         [[brand["id"]] * len(new_ids), new_ids, [label] * len(new_ids), new_arms,
                          [week] * len(new_ids)])
    return np.array(arms, dtype=object)


def decide_week(conn: psycopg.Connection, week: int) -> dict:
    """Decide every active member's offer for the week, log it with propensities, and export it."""
    brand = brand_row(conn)
    offers = load_offers(conn)
    feats = member_features(conn, week)
    n = len(feats)
    elig = eligibility_matrix(feats, offers)
    rules_choice = rules_policy(feats, offers, elig)
    arms = arms_for(conn, brand, feats, week)
    keys = feats["member_key"].tolist()
    salt = brand["salt"]

    choice = np.zeros(n, dtype=int)
    explored = np.zeros(n, dtype=bool)
    propensity = np.full(n, np.nan)
    pred_incr = np.full(n, np.nan)
    exp_cost = np.full(n, np.nan)
    policy = np.empty(n, dtype=object)

    pre = arms == "pre_program"
    choice[pre] = rules_choice[pre]
    policy[pre] = "rules"
    rules_arm = arms == "rules"
    choice[rules_arm] = rules_choice[rules_arm]
    policy[rules_arm] = "rules"
    policy[arms == "no_offer"] = "none"

    ml = np.flatnonzero(arms == "ml")
    for i in ml:
        if is_explored(salt, keys[i], week):
            options = np.flatnonzero(elig[i])          # includes 0 = no offer
            choice[i] = options[explore_pick(salt, keys[i], week, len(options))]
            explored[i] = True
            propensity[i] = 1.0 / len(options)
            policy[i] = "explore"
    exploit = ml[~explored[ml]]
    model = live_model(conn) if week >= PROGRAM_START else None
    lam, spend, budget = 0.0, 0.0, 0.0
    if len(exploit):
        if model is not None:
            budget = float(brand["budget_per_member"]) * len(exploit)
            ch, inc, cst, lam, spend = policy_choice(model, feats.iloc[exploit], offers, elig[exploit], budget)
            choice[exploit], pred_incr[exploit], exp_cost[exploit] = ch, inc, cst
            policy[exploit] = f"model:{model.version}"
        else:
            choice[exploit] = rules_choice[exploit]
            policy[exploit] = "rules"

    offer_ids = [None] + [o["id"] for o in offers]
    feat_mat = feats[FEATURES].to_numpy()
    feat_txt = ["{" + ",".join(f"{v:.6g}" for v in feat_mat[i]) + "}" if explored[i] else None for i in range(n)]
    db.insert_arrays(
        conn, "decisions",
        [("brand_id", "int"), ("member_id", "bigint"), ("week", "int"), ("arm", "text"), ("offer_id", "int"),
         ("rules_offer_id", "int"), ("explored", "boolean"), ("propensity", "real"), ("policy", "text"),
         ("predicted_incr", "real"), ("expected_cost", "real"), ("features", "text")],
        [[brand["id"]] * n, [int(x) for x in feats.index], [week] * n, list(arms), [offer_ids[c] for c in choice],
         [offer_ids[c] for c in rules_choice], explored.tolist(), [None if np.isnan(x) else float(x) for x in propensity],
         list(policy), [None if np.isnan(x) else float(x) for x in pred_incr],
         [None if np.isnan(x) else float(x) for x in exp_cost], feat_txt],
        casts={"features": "real[]"})

    counts = {o["code"]: int((choice == k + 1).sum()) for k, o in enumerate(offers)}
    counts["none"] = int((choice == 0).sum())
    conn.execute(
        """INSERT INTO allocations (brand_id, week, policy, lambda, budget, expected_spend, n_members, offer_counts)
           VALUES (app_brand(), %s, %s, %s, %s, %s, %s, %s)""",
        (week, f"model:{model.version}" if model else "rules", lam, budget, spend, n, json.dumps(counts)))
    code_of = {k + 1: o["code"] for k, o in enumerate(offers)}
    exp = export_week(conn, brand, week, [(keys[i], code_of[c]) for i, c in enumerate(choice) if c > 0])
    conn.execute("INSERT INTO audit_log (brand_id, actor, action, detail) VALUES (app_brand(), 'weekly-run', 'decide', %s)",
                 (json.dumps({"week": week, "members": n, "explored": int(explored.sum()), "export": exp}),))
    return {"week": week, "members": n, "explored": int(explored.sum()), "policy": f"model:{model.version}" if model else "rules",
            "lambda": lam, "budget": budget, "expected_spend": spend, "offer_counts": counts}


def run_week(conn: psycopg.Connection, brand_id: int, week: int, retrain: bool = True) -> dict:
    out: dict = {"brand_id": brand_id, "week": week}
    with db.tenant(conn, brand_id):
        brand = brand_row(conn)
        if retrain and week >= READOUT_START and brand["budget_per_member"] is not None:
            out["gate"] = gate_candidate(conn, brand, week)
        out["decide"] = decide_week(conn, week)
    return out
