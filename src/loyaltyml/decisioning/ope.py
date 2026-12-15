"""Doubly robust off-policy evaluation on the exploration logs, and the paired bootstrap the gate uses.

On an explored row the offer was drawn uniformly from the eligible options, so the logged propensity p is exact.
The doubly robust value of a policy pi on row i is

    q(x_i, pi(x_i)) + 1[a_i = pi(x_i)] / p_i * (r_i - q(x_i, a_i))

where q is a reward model fit on earlier data. Because p is known exactly, the estimate is unbiased whatever q
is; a good q only shrinks the variance. Comparing two policies on the same rows and resampling rows jointly
gives an interval for the difference that the promotion gate reads.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


def dr_contributions(q: np.ndarray, action: np.ndarray, propensity: np.ndarray, reward: np.ndarray,
                     policy: np.ndarray) -> np.ndarray:
    n = len(action)
    rows = np.arange(n)
    match = (action == policy).astype(float)
    return q[rows, policy] + match / propensity * (reward - q[rows, action])


def ips_contributions(action: np.ndarray, propensity: np.ndarray, reward: np.ndarray, policy: np.ndarray) -> np.ndarray:
    return (action == policy).astype(float) / propensity * reward


@dataclass
class PairedResult:
    value_a: float
    value_b: float
    diff: float
    ci_low: float
    ci_high: float
    n: int


def paired_bootstrap(contrib_a: np.ndarray, contrib_b: np.ndarray, ci: float, n_boot: int, seed: int = 11) -> PairedResult:
    """Interval for mean(a) - mean(b), resampling rows jointly so both policies see the same rows."""
    n = len(contrib_a)
    rng = np.random.default_rng(seed)
    d = contrib_a - contrib_b
    means = np.empty(n_boot)
    for s in range(0, n_boot, 100):
        m = min(100, n_boot - s)
        idx = rng.integers(0, n, size=(m, n))
        means[s:s + m] = d[idx].mean(axis=1)
    alpha = (1.0 - ci) / 2.0
    return PairedResult(float(contrib_a.mean()), float(contrib_b.mean()), float(d.mean()),
                        float(np.quantile(means, alpha)), float(np.quantile(means, 1.0 - alpha)), n)
