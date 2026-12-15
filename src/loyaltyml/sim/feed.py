"""Stand-in for the loyalty transaction feed: turns a week's decisions into visits, margin and redemptions.

In production this was the point-of-sale feed landing in the warehouse. Here the simulator draws each member's
week from the ground-truth response and writes member_weeks. It runs as the owner because it reads sim.*,
which application code (lml_app) cannot see.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import psycopg

from .. import db
from ..world import SPEC_BY_SLUG, OfferSpec
from .response import CARRY, expected_effects, uplift_matrix


@dataclass
class BrandSim:
    brand_id: int
    slug: str
    offers: list[OfferSpec]
    offer_index: dict[int, int]      # offers.id -> 1..K
    member_ids: np.ndarray
    pos: dict[int, int]
    joined_week: np.ndarray
    base_rate: np.ndarray
    margin_per_visit: np.ndarray
    sensitivity: np.ndarray
    u: np.ndarray                    # n x (K+1)

    @classmethod
    def load(cls, conn: psycopg.Connection, brand_id: int) -> "BrandSim":
        brand = conn.execute("SELECT slug FROM brands WHERE id = %s", (brand_id,)).fetchone()
        spec = SPEC_BY_SLUG[brand["slug"]]
        rows = conn.execute("SELECT id, code FROM offers WHERE brand_id = %s ORDER BY id", (brand_id,)).fetchall()
        by_code = {o.code: o for o in spec.offers}
        offers = [by_code[r["code"]] for r in rows]
        offer_index = {r["id"]: i + 1 for i, r in enumerate(rows)}
        m = conn.execute(
            """SELECT m.id, m.joined_week, m.app_user, m.morning_share, t.base_rate, t.margin_per_visit, t.sensitivity
                 FROM members m JOIN sim.member_traits t ON t.member_id = m.id
                WHERE m.brand_id = %s ORDER BY m.id""", (brand_id,)).fetchall()
        ids = np.array([r["id"] for r in m], dtype=np.int64)
        app = np.array([r["app_user"] for r in m], dtype=bool)
        morning = np.array([r["morning_share"] for r in m], dtype=float)
        sens = np.array([r["sensitivity"] for r in m], dtype=float)
        return cls(brand_id=brand_id, slug=brand["slug"], offers=offers, offer_index=offer_index, member_ids=ids,
                   pos={int(i): p for p, i in enumerate(ids)},
                   joined_week=np.array([r["joined_week"] for r in m], dtype=int),
                   base_rate=np.array([r["base_rate"] for r in m], dtype=float),
                   margin_per_visit=np.array([r["margin_per_visit"] for r in m], dtype=float),
                   sensitivity=sens, u=uplift_matrix(offers, sens, morning, app))

    def effects(self, member_ids: np.ndarray) -> dict[str, np.ndarray]:
        idx = np.array([self.pos[int(i)] for i in member_ids], dtype=int)
        eff = expected_effects(self.offers, self.base_rate[idx], self.margin_per_visit[idx], self.u[idx])
        eff["base_margin_week"] = self.base_rate[idx] * self.margin_per_visit[idx]
        return eff

    def simulate_week(self, conn: psycopg.Connection, week: int) -> int:
        rows = conn.execute(
            """SELECT member_id, week, offer_id FROM decisions
                WHERE brand_id = %s AND week BETWEEN %s AND %s AND offer_id IS NOT NULL""",
            (self.brand_id, week - len(CARRY) + 1, week)).fetchall()
        n = len(self.member_ids)
        lift = np.zeros(n)
        current = np.zeros(n, dtype=int)
        if rows:
            mids = np.fromiter((r["member_id"] for r in rows), dtype=np.int64, count=len(rows))
            p = np.searchsorted(self.member_ids, mids)          # member_ids are sorted by id
            k = np.fromiter((self.offer_index[r["offer_id"]] for r in rows), dtype=int, count=len(rows))
            lag = week - np.fromiter((r["week"] for r in rows), dtype=int, count=len(rows))
            np.add.at(lift, p, CARRY[lag] * self.u[p, k])
            now = lag == 0
            current[p[now]] = k[now]
        rng = np.random.default_rng([self.brand_id, week + 10_000, 7])
        active = self.joined_week <= week
        visits = rng.poisson(self.base_rate * (1.0 + lift))
        ticket = rng.lognormal(0.0, 0.25, size=n)
        margin = visits * self.margin_per_visit * ticket
        redeem_p = np.array([0.0] + [o.redeem_rate for o in self.offers])[current]
        face = np.array([0.0] + [o.face_value for o in self.offers])[current]
        redeemed = (current > 0) & (visits > 0) & (rng.random(n) < redeem_p)
        discount = np.where(redeemed, face, 0.0)
        sel = np.flatnonzero(active)
        db.copy_rows(conn, "member_weeks", ["brand_id", "member_id", "week", "visits", "margin", "discount", "redeemed"],
                     ((self.brand_id, int(self.member_ids[i]), week, int(visits[i]), round(float(margin[i]), 2),
                       round(float(discount[i]), 2), bool(redeemed[i])) for i in sel))
        return len(sel)
