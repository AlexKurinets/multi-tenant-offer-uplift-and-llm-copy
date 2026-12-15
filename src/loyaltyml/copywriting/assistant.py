"""The copy assistant: retrieve, generate, check, retry once, judge, store.

Copy is written per campaign, never per member: the model sees the offer record and the brand's documents and
nothing about any loyalty member. Personal touches (first names) are merge tags the messaging platform fills at
send time. Everything here runs inside the brand's tenant transaction.
"""
from __future__ import annotations

import json
import time
from dataclasses import dataclass
from datetime import date, timedelta

import psycopg

from ..params import MAX_ATTEMPTS
from .checks import feedback, run_checks
from .judge import ALL_CRITERIA, Judge
from .providers import CopyModel, CopyRequest, cost_usd
from .retrieval import brand_context

OFFER_VALID_DAYS = 6


@dataclass
class Brief:
    key: str
    offer: dict
    audience: str
    channels: list[str]
    send_date: date
    notes: str = ""


def generate_checked(conn: psycopg.Connection, brief: Brief, model: CopyModel, judge: Judge, prompt_version: str,
                     automated: list[str], record_alerts: bool = True) -> dict:
    brand = conn.execute("SELECT id, slug, name, voice FROM brands WHERE id = app_brand()").fetchone()
    voice = brand["voice"]
    expiry = brief.send_date + timedelta(days=OFFER_VALID_DAYS)
    prices = {r["name"]: float(r["price"]) for r in conn.execute("SELECT name, price FROM catalog_items WHERE active").fetchall()}
    chunks = brand_context(conn, f"{brief.offer['title']} {brief.audience} {brief.notes}")

    def mentions(text: str) -> list[dict]:
        return conn.execute("SELECT name, own_brand, active FROM catalog_mentions(%s)", (text,)).fetchall()

    attempts, fails, fb, codes = [], [], None, set()
    tokens_in = tokens_out = 0
    t0 = time.perf_counter()
    result = None
    for attempt in range(1, MAX_ATTEMPTS + 1):
        req = CopyRequest(key=brief.key, brand_slug=brand["slug"], brand_name=brand["name"], voice=voice, offer=brief.offer,
                          audience=brief.audience, channels=brief.channels, expiry=expiry, notes=brief.notes,
                          context=[c["text"] for c in chunks], prompt_version=prompt_version, attempt=attempt,
                          feedback=fb, feedback_codes=codes)
        result = model.generate(req)
        tokens_in += result.input_tokens
        tokens_out += result.output_tokens
        fails = run_checks(result.copy, brief.offer, voice, expiry, brief.channels, mentions, prices)
        attempts.append({"attempt": attempt, "failures": [f.as_dict() for f in fails]})
        if not fails:
            break
        fb, codes = feedback(fails), {f.code for f in fails}
    latency = time.perf_counter() - t0
    for a in attempts if record_alerts else []:
        for f in a["failures"]:
            if f["code"] == "cross_brand_product":
                conn.execute("INSERT INTO alerts (brand_id, kind, detail) VALUES (app_brand(), 'cross_brand_product', %s)",
                             (json.dumps({"brief": brief.key, "attempt": a["attempt"], "detail": f["detail"]}),))
    verdicts = {}
    for c in ALL_CRITERIA:
        if c in automated:
            v = judge.score(result.copy, brief.offer, voice, c)
            verdicts[c] = {"passed": v.passed, "reason": v.reason, "automated": True}
        else:
            verdicts[c] = {"passed": None, "reason": "scored by the marketer at review", "automated": False}
    return {
        "copy": result.copy, "attempts": attempts, "checks_passed": not fails,
        "status": "ready" if not fails else "flagged", "judge": verdicts,
        "judge_passed": all(v["passed"] for v in verdicts.values() if v["automated"]),
        "retrieved": [{"id": c["id"], "kind": c["kind"], "score": round(c["score"], 5)} for c in chunks],
        "latency_s": latency, "cost_usd": cost_usd(result.model, tokens_in, tokens_out), "provider": model.name,
    }


def draft_campaign(conn: psycopg.Connection, campaign_id: int, model: CopyModel, judge: Judge, prompt_version: str,
                   automated: list[str]) -> dict:
    c = conn.execute("SELECT * FROM campaigns WHERE id = %s", (campaign_id,)).fetchone()
    if c is None:
        raise LookupError(campaign_id)
    offer = conn.execute("SELECT * FROM offers WHERE id = %s", (c["offer_id"],)).fetchone()
    brief = Brief(key=f"campaign-{campaign_id}", offer=offer, audience=c["audience"], channels=list(c["channels"]),
                  send_date=c["send_date"], notes=c["notes"])
    r = generate_checked(conn, brief, model, judge, prompt_version, automated)
    row = conn.execute(
        """INSERT INTO drafts (brand_id, campaign_id, prompt_version, provider, attempts, payload, attempt_log, checks_passed,
                               judge, retrieved, status, latency_ms, cost_usd)
           VALUES (app_brand(), %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s) RETURNING id""",
        (campaign_id, prompt_version, r["provider"], len(r["attempts"]), json.dumps(r["copy"]), json.dumps(r["attempts"]),
         r["checks_passed"], json.dumps(r["judge"]), json.dumps(r["retrieved"]), r["status"], int(r["latency_s"] * 1000),
         r["cost_usd"])).fetchone()
    conn.execute("INSERT INTO audit_log (brand_id, actor, action, detail) VALUES (app_brand(), 'copy-assistant', 'draft', %s)",
                 (json.dumps({"campaign": campaign_id, "draft": row["id"], "status": r["status"]}),))
    return {"draft_id": row["id"], **r}


def levenshtein(a: str, b: str) -> int:
    if len(a) < len(b):
        a, b = b, a
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1]


def approve(conn: psycopg.Connection, draft_id: int, sent_copy: dict, actor: str) -> dict:
    """Record what the marketer actually sent: the character edit distance and whether it went out unedited."""
    d = conn.execute("SELECT * FROM drafts WHERE id = %s", (draft_id,)).fetchone()
    if d is None:
        raise LookupError(draft_id)

    def flat(c: dict) -> str:
        return "\n".join(f"{ch}.{k}={v}" for ch in sorted(c) for k, v in sorted(c[ch].items()))

    dist = levenshtein(flat(d["payload"]), flat(sent_copy))
    conn.execute("UPDATE drafts SET status = 'approved', approved_payload = %s, edit_distance = %s, first_pass = %s WHERE id = %s",
                 (json.dumps(sent_copy), dist, dist == 0, draft_id))
    conn.execute("UPDATE campaigns SET approved_at = now() WHERE id = %s", (d["campaign_id"],))
    conn.execute("INSERT INTO audit_log (brand_id, actor, action, detail) VALUES (app_brand(), %s, 'approve', %s)",
                 (actor, json.dumps({"draft": draft_id, "edit_distance": dist})))
    return {"draft_id": draft_id, "edit_distance": dist, "first_pass": dist == 0}
