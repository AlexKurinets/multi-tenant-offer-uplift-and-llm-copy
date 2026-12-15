"""Point-in-time member features as of a decision week.

Every aggregate uses weeks strictly before the decision week, so a model trained on week t's decisions never
sees anything that happened in week t or later. In production these were dbt models over the warehouse; here
the same windows are one SQL statement over member_weeks. Called inside a tenant transaction, so row-level
security limits it to one brand without a brand filter in the query.
"""
from __future__ import annotations

import pandas as pd
import psycopg

FEATURES = ["tenure_weeks", "visits_4w", "visits_12w", "margin_4w", "margin_12w", "redemptions_12w",
            "weeks_since_visit", "avg_margin_per_visit", "offers_4w", "app_user", "email_engaged", "morning_share"]

SQL = """
WITH mw AS (
  SELECT member_id, week, visits, margin - discount AS net, redeemed
    FROM member_weeks WHERE week BETWEEN %(w)s - 12 AND %(w)s - 1
), agg AS (
  SELECT member_id,
         sum(visits) FILTER (WHERE week >= %(w)s - 4)          AS visits_4w,
         sum(visits)                                          AS visits_12w,
         sum(net) FILTER (WHERE week >= %(w)s - 4)             AS margin_4w,
         sum(net)                                             AS margin_12w,
         sum(redeemed::int)                                   AS redemptions_12w,
         %(w)s - max(week) FILTER (WHERE visits > 0)           AS weeks_since_visit,
         sum(net) / NULLIF(sum(visits), 0)                    AS avg_margin_per_visit
    FROM mw GROUP BY member_id
), offers AS (
  SELECT member_id, count(*) AS offers_4w FROM decisions
   WHERE week BETWEEN %(w)s - 4 AND %(w)s - 1 AND offer_id IS NOT NULL GROUP BY member_id
)
SELECT m.id AS member_id, m.member_key, (%(w)s - m.joined_week) AS tenure_weeks,
       coalesce(a.visits_4w, 0) AS visits_4w, coalesce(a.visits_12w, 0) AS visits_12w,
       coalesce(a.margin_4w, 0)::float AS margin_4w, coalesce(a.margin_12w, 0)::float AS margin_12w,
       coalesce(a.redemptions_12w, 0) AS redemptions_12w, coalesce(a.weeks_since_visit, 13) AS weeks_since_visit,
       coalesce(a.avg_margin_per_visit, 0)::float AS avg_margin_per_visit, coalesce(o.offers_4w, 0) AS offers_4w,
       m.app_user::int AS app_user, m.email_engaged::int AS email_engaged, m.morning_share::float AS morning_share
  FROM members m
  LEFT JOIN agg a ON a.member_id = m.id
  LEFT JOIN offers o ON o.member_id = m.id
 WHERE m.joined_week <= %(w)s
 ORDER BY m.id
"""


def member_features(conn: psycopg.Connection, week: int) -> pd.DataFrame:
    rows = conn.execute(SQL, {"w": week}).fetchall()
    df = pd.DataFrame(rows, columns=["member_id", "member_key", *FEATURES])
    if df.empty:
        return df
    df[FEATURES] = df[FEATURES].astype(float)
    return df.set_index("member_id")


def load_offers(conn: psycopg.Connection) -> list[dict]:
    return conn.execute("SELECT * FROM offers WHERE active ORDER BY id").fetchall()
