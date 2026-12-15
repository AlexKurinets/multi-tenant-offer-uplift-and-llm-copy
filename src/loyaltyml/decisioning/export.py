"""Messaging-platform export. In production these were Braze and Klaviyo API calls; here an adapter writes the
same payload shape per platform to a file, one batch per brand and week, so a rerun replaces rather than
duplicates the batch."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Protocol

import psycopg

from ..config import settings


class MessagingExport(Protocol):
    platform: str

    def payload(self, member_key: str, offer_code: str, week: int) -> dict: ...


class BrazeShape:
    platform = "braze"

    def payload(self, member_key: str, offer_code: str, week: int) -> dict:
        return {"external_id": member_key, "attributes": {"weekly_offer_code": offer_code, "offer_week": week}}


class KlaviyoShape:
    platform = "klaviyo"

    def payload(self, member_key: str, offer_code: str, week: int) -> dict:
        return {"type": "profile", "attributes": {"external_id": member_key,
                                                   "properties": {"weekly_offer_code": offer_code, "offer_week": week}}}


ADAPTERS = {"braze": BrazeShape(), "klaviyo": KlaviyoShape()}


def export_week(conn: psycopg.Connection, brand: dict, week: int, rows: list[tuple[str, str]]) -> dict:
    """rows: (member_key, offer_code) for every member who gets an offer this week."""
    adapter = ADAPTERS[brand["messaging_platform"]]
    path = Path(settings().export_dir) / brand["slug"] / f"week_{week:+04d}.jsonl"
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    with tmp.open("w", encoding="utf-8") as f:
        for key, code in rows:
            f.write(json.dumps(adapter.payload(key, code, week)) + "\n")
    tmp.replace(path)
    conn.execute(
        """INSERT INTO export_batches (brand_id, week, platform, path, n_rows) VALUES (%s, %s, %s, %s, %s)
           ON CONFLICT (brand_id, week) DO UPDATE SET path = EXCLUDED.path, n_rows = EXCLUDED.n_rows, created_at = now()""",
        (brand["id"], week, adapter.platform, str(path), len(rows)))
    return {"platform": adapter.platform, "path": str(path), "n_rows": len(rows)}
