"""Per-brand LightGBM models.

The uplift model is an S-learner: one regressor of 28-day gross margin net of discounts with the offer as a
categorical feature, so the incremental margin of offer k is f(x, k) - f(x, no offer). A second classifier
predicts the chance of redeeming offer k, which prices the expected discount cost for the budget. Both train
only on randomized exploration decisions, where the offer a member got is independent of who they are.
"""
from __future__ import annotations

from dataclasses import dataclass

import lightgbm as lgb
import numpy as np
import pandas as pd

from ..config import settings
from .features import FEATURES


def _params(objective: str) -> dict:
    return dict(objective=objective, learning_rate=0.05, num_leaves=7, min_data_in_leaf=50, feature_fraction=0.9,
                bagging_fraction=0.8, bagging_freq=1, lambda_l2=1.0, cat_smooth=10, verbose=-1, seed=7,
                deterministic=True, force_row_wise=True, num_threads=settings().lgbm_threads)


ROUNDS = 400


@dataclass
class UpliftModel:
    version: str
    kind: str
    offer_codes: list[str]
    margin: lgb.Booster | None
    redeem: lgb.Booster
    trained_week: int
    n_train_rows: int

    @property
    def n_options(self) -> int:
        return len(self.offer_codes) + 1

    def _stack(self, X: pd.DataFrame) -> tuple[pd.DataFrame, int]:
        n = len(X)
        offer = np.repeat(np.arange(self.n_options), n)
        big = pd.concat([X[FEATURES].reset_index(drop=True)] * self.n_options, ignore_index=True)
        big["offer"] = pd.Categorical(offer, categories=list(range(self.n_options)))
        return big, n

    def predict_margin(self, X: pd.DataFrame) -> np.ndarray:
        big, n = self._stack(X)
        return self.margin.predict(big).reshape(self.n_options, n).T

    def predict_redeem(self, X: pd.DataFrame) -> np.ndarray:
        big, n = self._stack(X)
        p = self.redeem.predict(big).reshape(self.n_options, n).T
        p[:, 0] = 0.0
        return p

    def incr_cost(self, X: pd.DataFrame, face: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        m = self.predict_margin(X)
        incr = m - m[:, [0]]
        cost = self.predict_redeem(X) * face[None, :]
        return incr, cost

    def to_row(self) -> dict:
        return {"version": self.version, "kind": self.kind, "offer_codes": self.offer_codes,
                "features": FEATURES, "margin_model": self.margin.model_to_string() if self.margin else "",
                "redeem_model": self.redeem.model_to_string(), "trained_week": self.trained_week,
                "n_train_rows": self.n_train_rows}

    @classmethod
    def from_row(cls, r: dict) -> "UpliftModel":
        return cls(version=r["version"], kind=r["kind"], offer_codes=list(r["offer_codes"]),
                   margin=lgb.Booster(model_str=r["margin_model"]) if r["margin_model"] else None,
                   redeem=lgb.Booster(model_str=r["redeem_model"]), trained_week=r["trained_week"],
                   n_train_rows=r["n_train_rows"])


def _cat(offer: np.ndarray, n_options: int) -> pd.Categorical:
    return pd.Categorical(offer.astype(int), categories=list(range(n_options)))


def train_uplift(rows: pd.DataFrame, offer_codes: list[str], version: str, week: int) -> UpliftModel:
    """rows: FEATURES + option (0..K) + outcome (28-day net margin) + redeemed (bool, offer week)."""
    n_options = len(offer_codes) + 1
    X = rows[FEATURES].reset_index(drop=True).copy()
    X["offer"] = _cat(rows["option"].to_numpy(), n_options)
    margin = lgb.train(_params("regression"), lgb.Dataset(X, rows["outcome"].to_numpy(), categorical_feature=["offer"]),
                       num_boost_round=ROUNDS)
    has_offer = rows["option"].to_numpy() > 0
    Xr = X[has_offer]
    redeem = lgb.train(_params("binary"), lgb.Dataset(Xr, rows["redeemed"].to_numpy()[has_offer].astype(int),
                                                      categorical_feature=["offer"]), num_boost_round=150)
    return UpliftModel(version, "uplift", offer_codes, margin, redeem, week, len(rows))


def train_naive(rows: pd.DataFrame, offer_codes: list[str], version: str, week: int) -> UpliftModel:
    """The first version's mistake: a redemption model fit to historical (non-randomized) rules decisions."""
    n_options = len(offer_codes) + 1
    has_offer = rows["option"].to_numpy() > 0
    X = rows[FEATURES].reset_index(drop=True).copy()
    X["offer"] = _cat(rows["option"].to_numpy(), n_options)
    redeem = lgb.train(_params("binary"), lgb.Dataset(X[has_offer], rows["redeemed"].to_numpy()[has_offer].astype(int),
                                                      categorical_feature=["offer"]), num_boost_round=150)
    return UpliftModel(version, "naive", offer_codes, None, redeem, week, int(has_offer.sum()))
