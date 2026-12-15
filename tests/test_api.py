"""The HTTP API: signed tokens decide the tenant, and RLS makes other brands' rows invisible."""

import pytest
from fastapi.testclient import TestClient

from loyaltyml import db
from loyaltyml.api import app
from loyaltyml.auth import InvalidToken, make_token, verify_token
from loyaltyml.decisioning.readout import readout


@pytest.fixture(scope="module")
def client(seeded):
    return TestClient(app)


def auth(brand_id, secret="test-secret", ttl=600):
    return {"Authorization": f"Bearer {make_token(brand_id, secret, ttl)}"}


def test_tokens_verify_and_reject_tampering():
    t = make_token(3, "s", 60)
    assert verify_token(t, "s") == 3
    brand, exp, sig = t.split(".")
    for bad in (f"4.{exp}.{sig}", f"{brand}.{int(exp) + 1}.{sig}", t + "x", "garbage"):
        with pytest.raises(InvalidToken):
            verify_token(bad, "s")
    with pytest.raises(InvalidToken):
        verify_token(make_token(3, "s", -10), "s")
    with pytest.raises(InvalidToken):
        verify_token(t, "other-secret")


def test_health_and_auth_required(client, brands):
    assert client.get("/health").json()["brands"] == 3
    assert client.get("/v1/offers").status_code == 401
    assert client.get("/v1/offers", headers=auth(brands["brindlewood"], secret="wrong")).status_code == 401
    assert client.get("/v1/offers", headers=auth(brands["brindlewood"], ttl=-5)).status_code == 401


def test_offers_are_the_callers_own(client, brands):
    codes = [o["code"] for o in client.get("/v1/offers", headers=auth(brands["harbor-slice"])).json()]
    assert codes and all(c.startswith("HS-") for c in codes)


def test_campaign_draft_round_trip_and_cross_tenant_404(client, brands):
    bw, qf = brands["brindlewood"], brands["quillfeather"]
    r = client.post("/v1/campaigns", headers=auth(bw), json={"offer_code": "BW-WINBACK", "audience": "lapsed members",
                                                              "channels": ["email", "sms"]})
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["status"] == "ready" and set(body["copy"]) == {"email", "sms"}
    assert "Reply STOP to opt out" in body["copy"]["sms"]["text"]
    did = body["draft_id"]
    assert client.get(f"/v1/drafts/{did}", headers=auth(bw)).status_code == 200
    assert client.get(f"/v1/drafts/{did}", headers=auth(qf)).status_code == 404
    assert client.post(f"/v1/drafts/{did}/approve", headers=auth(qf), json={"copy_sent": body["copy"]}).status_code == 404
    ok = client.post(f"/v1/drafts/{did}/approve", headers=auth(bw), json={"copy_sent": body["copy"]}).json()
    assert ok["first_pass"] is True
    m = client.get("/v1/copy-metrics", headers=auth(bw)).json()
    assert m["approved"] >= 1 and m["first_pass_rate"] is not None


def test_other_brands_offer_codes_do_not_resolve(client, brands):
    r = client.post("/v1/campaigns", headers=auth(brands["brindlewood"]), json={"offer_code": "HS-KNOTS"})
    assert r.status_code == 404
    r = client.post("/v1/campaigns", headers=auth(brands["brindlewood"]), json={"offer_code": "BW-DRINK1", "channels": ["fax"]})
    assert r.status_code == 422


def test_readout_gates_and_allocations(client, brands, conn):
    bid = brands["harbor-slice"]
    with db.tenant(conn, bid):
        readout(conn)
    r = client.get("/v1/readout", headers=auth(bid)).json()
    assert r["brand"] == "harbor-slice" and "margin_cuped" in r["ml_vs_rules"]
    last = conn.execute("SELECT max(week) AS w FROM member_weeks").fetchone()["w"]
    gates = client.get("/v1/gates", headers=auth(bid)).json()
    assert len(gates) == last + 1 and gates[0]["week"] == 0
    alloc = client.get("/v1/allocations", headers=auth(bid)).json()
    assert alloc[-1]["week"] == last


def test_new_member_decision_uses_the_same_arm_hash(client, brands):
    r = client.post("/v1/decisions/new-member", headers=auth(brands["brindlewood"]),
                    json={"member_key": "newmember-0001", "app_user": True}).json()
    assert r["arm"] in {"ml", "rules", "no_offer"}
    if r["arm"] == "no_offer":
        assert r["offer_code"] is None
    else:
        assert r["offer_code"] is None or r["offer_code"].startswith("BW-")


def test_retrieval_endpoint_is_scoped(client, brands):
    hits = client.get("/v1/retrieve", params={"q": "Garlic Knots pickup"}, headers=auth(brands["quillfeather"])).json()
    assert hits and all("Garlic Knots" not in h["text"] for h in hits)
