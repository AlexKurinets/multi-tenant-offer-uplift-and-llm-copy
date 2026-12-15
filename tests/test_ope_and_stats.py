"""Off-policy evaluation, the paired bootstrap, Cohen's kappa and CUPED, checked against known answers."""
import numpy as np

from loyaltyml.copywriting.calibration import cohen_kappa
from loyaltyml.decisioning.ope import dr_contributions, ips_contributions, paired_bootstrap
from loyaltyml.decisioning.readout import compare, cuped


def logged_bandit(n, seed=0):
    """Two member types, three options, uniform logging. True mean reward per (type, option) is known."""
    rng = np.random.default_rng(seed)
    means = np.array([[10.0, 12.0, 9.0], [10.0, 9.5, 13.0]])
    t = rng.integers(0, 2, n)
    a = rng.integers(0, 3, n)
    r = means[t, a] + rng.normal(0, 8.0, n)
    p = np.full(n, 1 / 3)
    return t, a, r, p, means


def test_doubly_robust_is_unbiased_and_tighter_than_ips():
    t, a, r, p, means = logged_bandit(30000)
    policy = np.where(t == 0, 1, 2)                       # the best option per type
    truth = means[t, policy].mean()
    q = means[t][:, :] + 0.5                              # a slightly wrong reward model
    dr = dr_contributions(q, a, p, r, policy)
    ips = ips_contributions(a, p, r, policy)
    assert abs(dr.mean() - truth) < 3 * dr.std() / np.sqrt(len(dr))
    assert abs(ips.mean() - truth) < 3 * ips.std() / np.sqrt(len(ips))
    assert dr.std() < ips.std()


def test_dr_stays_unbiased_with_a_bad_reward_model():
    t, a, r, p, means = logged_bandit(30000, seed=1)
    policy = np.where(t == 0, 1, 2)
    q = np.zeros((len(t), 3))                             # useless model: exact propensities still carry it
    dr = dr_contributions(q, a, p, r, policy)
    assert abs(dr.mean() - means[t, policy].mean()) < 3 * dr.std() / np.sqrt(len(dr))


def test_gate_interval_rejects_identical_policies_and_accepts_a_better_one():
    t, a, r, p, means = logged_bandit(20000, seed=2)
    q = means[t]
    best = np.where(t == 0, 1, 2)
    same = paired_bootstrap(dr_contributions(q, a, p, r, best), dr_contributions(q, a, p, r, best), 0.90, 300)
    assert same.diff == 0 and not same.ci_low > 0
    worse = np.zeros(len(t), dtype=int)
    better = paired_bootstrap(dr_contributions(q, a, p, r, best), dr_contributions(q, a, p, r, worse), 0.99, 600)
    true_gap = (means[t, best] - means[t, 0]).mean()
    assert better.ci_low > 0 and better.ci_low < true_gap < better.ci_high


def test_cohen_kappa_known_values():
    assert cohen_kappa([1, 0, 1, 0], [1, 0, 1, 0]) == 1.0
    # 80% raw agreement, but both raters pass 90%: chance agreement is 0.82, so kappa is negative
    a = [1] * 9 + [0]
    b = [1] * 8 + [0, 1]
    assert abs(cohen_kappa(a, b) - (0.8 - 0.82) / (1 - 0.82)) < 1e-9
    rng = np.random.default_rng(0)
    assert abs(cohen_kappa(rng.random(5000) < 0.5, rng.random(5000) < 0.5)) < 0.05


def test_cuped_keeps_the_effect_and_narrows_the_interval():
    rng = np.random.default_rng(4)
    n = 3000
    pre = rng.lognormal(3.5, 0.6, 2 * n)
    y = pre * 1.1 + rng.normal(0, 8, 2 * n)
    y[:n] *= 1.03                                         # a 3% lift for arm A
    adj, theta = cuped(y, pre)
    raw = compare(y[:n], y[n:], seed=1, n_boot=400)
    cup = compare(adj[:n], adj[n:], seed=1, n_boot=400)
    assert theta > 0.9
    assert (cup["ci_high"] - cup["ci_low"]) < 0.5 * (raw["ci_high"] - raw["ci_low"])
    assert cup["ci_low"] < 0.03 < cup["ci_high"]


def test_aa_comparison_covers_zero():
    rng = np.random.default_rng(5)
    covered = 0
    for s in range(30):
        y = rng.lognormal(3.0, 0.8, 1200)
        r = compare(y[:600], y[600:], seed=s, n_boot=300)
        covered += r["ci_low"] < 0 < r["ci_high"]
    assert covered >= 26
