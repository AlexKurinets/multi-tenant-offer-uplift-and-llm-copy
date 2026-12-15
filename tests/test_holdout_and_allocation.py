"""Holdout hashing, exploration draws, rules and the budget allocation: pure functions, no database."""
import numpy as np
import pandas as pd

from loyaltyml.decisioning.features import FEATURES
from loyaltyml.decisioning.holdout import assign_arm, explore_pick, is_explored
from loyaltyml.decisioning.policies import allocate, eligibility_matrix, rules_policy
from loyaltyml.params import holdout_label

KEYS = [f"member-{i:06d}" for i in range(20000)]


def test_arm_shares_match_the_design():
    arms = [assign_arm("salt-a", k, "holdout-2026") for k in KEYS]
    share = {a: arms.count(a) / len(arms) for a in ("rules", "no_offer", "ml")}
    assert abs(share["rules"] - 0.05) < 0.006
    assert abs(share["no_offer"] - 0.02) < 0.004
    assert abs(share["ml"] - 0.93) < 0.008


def test_arms_are_persistent_and_salted_per_brand():
    a = [assign_arm("salt-a", k, "holdout-2026") for k in KEYS[:2000]]
    assert a == [assign_arm("salt-a", k, "holdout-2026") for k in KEYS[:2000]]
    b = [assign_arm("salt-b", k, "holdout-2026") for k in KEYS[:2000]]
    assert a != b


def test_yearly_reassignment_reshuffles_independently():
    now = {k: assign_arm("salt-a", k, "holdout-2026") for k in KEYS}
    nxt = {k: assign_arm("salt-a", k, "holdout-2027") for k in KEYS}
    held = [k for k, a in now.items() if a == "rules"]
    still = sum(nxt[k] == "rules" for k in held) / len(held)
    assert still < 0.12          # about 5% if independent, never "the same people forever"
    assert holdout_label(-12) == "holdout-2026" and holdout_label(40) == "holdout-2027"


def test_exploration_share_and_uniform_pick():
    explored = [k for k in KEYS if is_explored("salt-a", k, 3)]
    assert abs(len(explored) / len(KEYS) - 0.10) < 0.01
    picks = np.bincount([explore_pick("salt-a", k, 3, 6) for k in KEYS], minlength=6)
    assert picks.min() > 0.9 * len(KEYS) / 6 and picks.max() < 1.1 * len(KEYS) / 6
    # a different week draws a different slice
    assert set(explored) != {k for k in KEYS if is_explored("salt-a", k, 4)}


def test_allocation_unconstrained_takes_best_positive_option():
    incr = np.array([[0, 2.0, 1.0], [0, -1.0, -0.5], [0, 0.5, 3.0]])
    cost = np.array([[0, 1.0, 1.0], [0, 1.0, 1.0], [0, 1.0, 1.0]])
    elig = np.ones_like(incr, dtype=bool)
    ch, lam, spend = allocate(incr, cost, elig, budget=100.0)
    assert ch.tolist() == [1, 0, 2] and lam == 0.0 and spend == 2.0


def test_allocation_respects_budget_and_eligibility():
    rng = np.random.default_rng(3)
    incr = np.column_stack([np.zeros(500), rng.normal(1, 1, (500, 4))])
    cost = np.column_stack([np.zeros(500), rng.uniform(0.2, 2.0, (500, 4))])
    elig = np.column_stack([np.ones(500, bool), rng.random((500, 4)) < 0.7])
    full, _, full_spend = allocate(incr, cost, elig, 1e9)
    budget = 0.4 * full_spend
    ch, lam, spend = allocate(incr, cost, elig, budget)
    assert spend <= budget + 1e-9 and spend > 0.9 * budget
    assert lam > 0
    assert elig[np.arange(500), ch].all()
    # a binding budget can only lower total incremental margin
    rows = np.arange(500)
    assert incr[rows, ch].sum() <= incr[rows, full].sum()


def _features(**cols):
    n = len(next(iter(cols.values())))
    df = pd.DataFrame({f: np.zeros(n) for f in FEATURES})
    for k, v in cols.items():
        df[k] = v
    return df


def test_rules_policy_segments():
    offers = [{"code": "D", "rules_role": "default", "eligibility": {}},
              {"code": "L", "rules_role": "loyal", "eligibility": {}},
              {"code": "R", "rules_role": "at_risk", "eligibility": {}},
              {"code": "W", "rules_role": "lapsed", "eligibility": {"min_weeks_since_visit": 3}},
              {"code": "N", "rules_role": "new", "eligibility": {"max_tenure_weeks": 8}}]
    f = _features(weeks_since_visit=[0, 0, 2, 5, 0], visits_12w=[1, 30, 3, 0, 2], tenure_weeks=[50, 50, 50, 50, 3])
    elig = eligibility_matrix(f, offers)
    codes = [offers[k - 1]["code"] for k in rules_policy(f, offers, elig)]
    assert codes == ["D", "L", "R", "W", "N"]
    assert not elig[0, 5] and elig[4, 5]   # the welcome offer (column 5) only for tenure <= 8
