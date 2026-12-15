"""FastAPI service for brand users: offers, decisions, readouts, models, and the copy assistant.

Every request carries a signed token; the brand comes from the token alone, and every handler runs its queries
inside db.tenant(), so row-level security scopes the request to that brand. A brand asking for another brand's
draft gets a 404, because the row is invisible to it, not because a handler remembered to check.
"""
from __future__ import annotations

from contextlib import contextmanager
from datetime import date

import numpy as np
import pandas as pd
from fastapi import Depends, FastAPI, Header, HTTPException
from pydantic import BaseModel, Field

from . import db
from .auth import InvalidToken, verify_token
from .config import settings
from .copywriting.assistant import approve, draft_campaign
from .copywriting.calibration import automated_criteria
from .copywriting.judge import make_judge
from .copywriting.providers import make_copy_model
from .copywriting.retrieval import retrieve
from .decisioning.features import FEATURES, load_offers
from .decisioning.holdout import assign_arm
from .decisioning.pipeline import brand_row, face_vector, live_model, policy_choice
from .decisioning.policies import eligibility_matrix
from .params import holdout_label

app = FastAPI(title="Offer decisioning and brand copy", version="1.0.0")


def brand_from_token(authorization: str = Header(default="")) -> int:
    if not authorization.lower().startswith("bearer "):
        raise HTTPException(401, "missing bearer token")
    try:
        return verify_token(authorization.split(" ", 1)[1].strip(), settings().token_secret)
    except InvalidToken as e:
        raise HTTPException(401, str(e)) from e


@contextmanager
def tenant_conn(brand_id: int):
    with db.connect() as conn:
        with db.tenant(conn, brand_id):
            yield conn


@app.get("/health")
def health() -> dict:
    with db.connect() as conn:
        n = conn.execute("SELECT count(*) AS n FROM brands").fetchone()["n"]
    return {"status": "ok", "brands": n}


@app.get("/v1/brand")
def get_brand(brand_id: int = Depends(brand_from_token)) -> dict:
    with tenant_conn(brand_id) as conn:
        b = brand_row(conn)
        live = live_model(conn)
        return {"slug": b["slug"], "name": b["name"], "messaging_platform": b["messaging_platform"],
                "budget_per_member": float(b["budget_per_member"]) if b["budget_per_member"] is not None else None,
                "live_model": live.version if live else None}


@app.get("/v1/offers")
def get_offers(brand_id: int = Depends(brand_from_token)) -> list[dict]:
    with tenant_conn(brand_id) as conn:
        return [{k: o[k] for k in ("code", "title", "offer_type", "face_value", "eligibility", "exclusions")}
                for o in load_offers(conn)]


@app.get("/v1/allocations")
def get_allocations(brand_id: int = Depends(brand_from_token)) -> list[dict]:
    with tenant_conn(brand_id) as conn:
        return conn.execute("SELECT week, policy, lambda, budget, expected_spend, n_members, offer_counts FROM allocations ORDER BY week").fetchall()


@app.get("/v1/gates")
def get_gates(brand_id: int = Depends(brand_from_token)) -> list[dict]:
    with tenant_conn(brand_id) as conn:
        return conn.execute("SELECT week, candidate_version, incumbent, n_eval_rows, diff, ci_low, ci_high, promoted FROM gate_runs ORDER BY week").fetchall()


@app.get("/v1/readout")
def get_readout(brand_id: int = Depends(brand_from_token)) -> dict:
    with tenant_conn(brand_id) as conn:
        r = conn.execute("SELECT payload FROM readouts ORDER BY id DESC LIMIT 1").fetchone()
        if r is None:
            raise HTTPException(404, "no readout yet")
        return r["payload"]


class NewMember(BaseModel):
    member_key: str = Field(min_length=8, max_length=64)
    app_user: bool = False
    email_engaged: bool = False
    morning_share: float = Field(default=0.5, ge=0, le=1)
    week: int = 12


@app.post("/v1/decisions/new-member")
def decide_new_member(body: NewMember, brand_id: int = Depends(brand_from_token)) -> dict:
    """On-demand decision for a member who signed up mid-week: same arm hash, same model, same budget price."""
    with tenant_conn(brand_id) as conn:
        b = brand_row(conn)
        offers = load_offers(conn)
        arm = assign_arm(b["salt"], body.member_key, holdout_label(body.week))
        x = pd.DataFrame([{f: 0.0 for f in FEATURES}])
        x["weeks_since_visit"] = 13.0
        x["app_user"], x["email_engaged"], x["morning_share"] = float(body.app_user), float(body.email_engaged), body.morning_share
        elig = eligibility_matrix(x, offers)
        code, policy = None, arm
        if arm == "ml":
            model = live_model(conn)
            if model is not None:
                incr, cost = model.incr_cost(x, face_vector(offers))
                lam = conn.execute("SELECT lambda FROM allocations ORDER BY week DESC LIMIT 1").fetchone()
                score = np.where(elig, incr - (lam["lambda"] if lam else 0.0) * cost, -np.inf)
                score[:, 0] = 0.0
                k = int(np.argmax(score[0]))
                policy = f"model:{model.version}"
            else:
                k = int(policy_choice(None, x, offers, elig, 0.0)[0][0])
                policy = "rules"
        elif arm == "rules":
            k = int(policy_choice(None, x, offers, elig, 0.0)[0][0])
        else:
            k = 0
        if k > 0:
            code = offers[k - 1]["code"]
        return {"arm": arm, "policy": policy, "offer_code": code}


@app.get("/v1/retrieve")
def get_retrieve(q: str, brand_id: int = Depends(brand_from_token)) -> list[dict]:
    with tenant_conn(brand_id) as conn:
        return [{"kind": r["kind"], "text": r["text"], "score": round(r["score"], 5)} for r in retrieve(conn, q)]


class CampaignIn(BaseModel):
    offer_code: str
    audience: str = "all members"
    channels: list[str] = ["push", "email", "sms"]
    send_date: date = date(2026, 8, 24)
    notes: str = ""


@app.post("/v1/campaigns")
def create_campaign(body: CampaignIn, brand_id: int = Depends(brand_from_token)) -> dict:
    """Create a campaign and draft its copy: retrieve, generate, check, retry once, judge."""
    bad = set(body.channels) - {"push", "email", "sms"}
    if bad or not body.channels:
        raise HTTPException(422, f"unknown channels {sorted(bad)}")
    s = settings()
    with db.connect() as conn:
        automated = automated_criteria(conn)
        with db.tenant(conn, brand_id):
            offer = conn.execute("SELECT id FROM offers WHERE code = %s AND active", (body.offer_code,)).fetchone()
            if offer is None:
                raise HTTPException(404, "offer not found")
            cid = conn.execute(
                """INSERT INTO campaigns (brand_id, offer_id, audience, channels, send_date, notes)
                   VALUES (app_brand(), %s, %s, %s, %s, %s) RETURNING id""",
                (offer["id"], body.audience, body.channels, body.send_date, body.notes)).fetchone()["id"]
            draft = draft_campaign(conn, cid, make_copy_model(s.copy_provider, s.copy_model),
                                   make_judge(s.judge_provider, s.judge_model), s.prompt_version, automated)
    return {"campaign_id": cid, **draft}


@app.get("/v1/drafts/{draft_id}")
def get_draft(draft_id: int, brand_id: int = Depends(brand_from_token)) -> dict:
    with tenant_conn(brand_id) as conn:
        d = conn.execute("SELECT * FROM drafts WHERE id = %s", (draft_id,)).fetchone()
        if d is None:
            raise HTTPException(404, "draft not found")
        return d


class ApproveIn(BaseModel):
    copy_sent: dict
    actor: str = "marketer"


@app.post("/v1/drafts/{draft_id}/approve")
def approve_draft(draft_id: int, body: ApproveIn, brand_id: int = Depends(brand_from_token)) -> dict:
    with tenant_conn(brand_id) as conn:
        try:
            return approve(conn, draft_id, body.copy_sent, body.actor)
        except LookupError:
            raise HTTPException(404, "draft not found") from None


@app.get("/v1/copy-metrics")
def copy_metrics(brand_id: int = Depends(brand_from_token)) -> dict:
    """Layer 4, online: first-pass approval and edit distance on approved drafts, and how many were flagged."""
    with tenant_conn(brand_id) as conn:
        r = conn.execute(
            """SELECT count(*) FILTER (WHERE status = 'approved') AS approved,
                      avg(first_pass::int) FILTER (WHERE status = 'approved')::float AS first_pass_rate,
                      avg(edit_distance) FILTER (WHERE status = 'approved')::float AS mean_edit_distance,
                      count(*) FILTER (WHERE status = 'flagged') AS flagged, count(*) AS drafts
                 FROM drafts""").fetchone()
        alerts = conn.execute("SELECT count(*) AS n FROM alerts").fetchone()["n"]
        return {**r, "alerts": alerts}
