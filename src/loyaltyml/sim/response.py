"""Ground-truth response model of the synthetic market.

A member visits Poisson(base_rate * (1 + lift)) times a week. An offer received in week t lifts the visit rate
in weeks t..t+3 by u * CARRY[d], where u = offer.lift * sensitivity * affinity. Frequent visitors have low
sensitivity: they come anyway, redeem anyway, and an offer mostly hands them a discount. A visit in the offer's
week redeems it with probability redeem_rate, which costs the brand face_value.
"""
from __future__ import annotations

import numpy as np

from ..world import OfferSpec

CARRY = np.array([1.0, 0.5, 0.25, 0.1])
CARRY_SUM = float(CARRY.sum())


def draw_sensitivity(rng: np.random.Generator, base_rate: np.ndarray, rate_median: float) -> np.ndarray:
    noise = rng.lognormal(0.0, 0.35, size=base_rate.shape)
    return np.clip(1.6 * np.exp(-base_rate / rate_median) * noise, 0.02, 3.0)


def affinity(spec: OfferSpec, morning_share: np.ndarray, app_user: np.ndarray) -> np.ndarray:
    if spec.affinity == "morning":
        return 0.4 + 1.2 * morning_share
    if spec.affinity == "app":
        return np.where(app_user, 1.5, 0.6)
    return np.ones_like(morning_share, dtype=float)


def uplift_matrix(offers: list[OfferSpec], sensitivity, morning_share, app_user) -> np.ndarray:
    """u[i, k] for k = 0 (no offer) .. K."""
    cols = [np.zeros_like(sensitivity, dtype=float)]
    for o in offers:
        cols.append(o.lift * sensitivity * affinity(o, morning_share, app_user))
    return np.column_stack(cols)


def expected_effects(offers: list[OfferSpec], base_rate, margin_per_visit, u) -> dict[str, np.ndarray]:
    """Expected 28-day effect of one week's offer against no offer, holding other weeks fixed.

    incremental margin = margin * base_rate * u * sum(CARRY) - face * redeem * P(at least one visit that week)
    """
    n, k1 = u.shape
    face = np.array([0.0] + [o.face_value for o in offers])
    redeem = np.array([0.0] + [o.redeem_rate for o in offers])
    p_visit = 1.0 - np.exp(-base_rate[:, None] * (1.0 + u))
    exp_redeem = redeem[None, :] * p_visit
    exp_cost = face[None, :] * exp_redeem
    gain = margin_per_visit[:, None] * base_rate[:, None] * u * CARRY_SUM
    return {"incremental": gain - exp_cost, "redemption": exp_redeem, "cost": exp_cost, "gain": gain}
