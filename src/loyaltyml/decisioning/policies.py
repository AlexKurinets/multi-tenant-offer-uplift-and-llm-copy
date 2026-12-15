"""Eligibility, the business-as-usual RFM rules, and the budget-constrained allocation.

Column 0 of every matrix is "no offer"; columns 1..K follow the brand's offers in id order.
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def eligibility_matrix(features: pd.DataFrame, offers: list[dict]) -> np.ndarray:
    n = len(features)
    cols = [np.ones(n, dtype=bool)]
    wsv = features["weeks_since_visit"].to_numpy()
    tenure = features["tenure_weeks"].to_numpy()
    app = features["app_user"].to_numpy() > 0
    for o in offers:
        e = o.get("eligibility") or {}
        ok = np.ones(n, dtype=bool)
        if "min_weeks_since_visit" in e:
            ok &= wsv >= e["min_weeks_since_visit"]
        if "max_tenure_weeks" in e:
            ok &= tenure <= e["max_tenure_weeks"]
        if e.get("app_only"):
            ok &= app
        cols.append(ok)
    return np.column_stack(cols)


def rules_policy(features: pd.DataFrame, offers: list[dict], eligible: np.ndarray) -> np.ndarray:
    """The RFM rules the brands' marketers ran before: every member gets an offer every week.

    new members get the welcome offer, lapsed members the win-back offer, the top quarter by visits the points
    multiplier, members two or more weeks quiet the at-risk offer, everyone else the default offer.
    """
    role = {o.get("rules_role"): k + 1 for k, o in enumerate(offers) if o.get("rules_role")}
    n = len(features)
    choice = np.full(n, role["default"], dtype=int)
    wsv = features["weeks_since_visit"].to_numpy()
    visits_12w = features["visits_12w"].to_numpy()
    loyal_cut = np.quantile(visits_12w, 0.75) if n else 0.0
    if "at_risk" in role:
        choice = np.where(wsv >= 2, role["at_risk"], choice)
    if "loyal" in role:
        choice = np.where((wsv < 2) & (visits_12w >= max(loyal_cut, 1.0)), role["loyal"], choice)
    if "lapsed" in role:
        choice = np.where(eligible[:, role["lapsed"]], role["lapsed"], choice)
    if "new" in role:
        choice = np.where(eligible[:, role["new"]], role["new"], choice)
    return choice


def allocate(incr: np.ndarray, cost: np.ndarray, eligible: np.ndarray, budget: float,
             iters: int = 60) -> tuple[np.ndarray, float, float]:
    """Pick one option per member maximizing incremental margin within an expected-discount budget.

    Each member takes argmax_k (incr[k] - lambda * cost[k]) over eligible options, where "no offer" scores 0.
    lambda is the shadow price of a discount dollar, found by bisection so that expected spend fits the budget.
    Returns (choice, lambda, expected_spend).
    """
    def pick(lam: float) -> tuple[np.ndarray, float]:
        score = np.where(eligible, incr - lam * cost, -np.inf)
        score[:, 0] = 0.0
        ch = np.argmax(score, axis=1)
        return ch, float(cost[np.arange(len(ch)), ch].sum())

    ch, spend = pick(0.0)
    if spend <= budget:
        return ch, 0.0, spend
    lo, hi = 0.0, 1.0
    while pick(hi)[1] > budget:
        hi *= 2.0
        if hi > 1e6:
            break
    for _ in range(iters):
        mid = 0.5 * (lo + hi)
        if pick(mid)[1] > budget:
            lo = mid
        else:
            hi = mid
    ch, spend = pick(hi)
    return ch, hi, spend
