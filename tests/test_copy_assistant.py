"""The copy assistant end to end against Postgres, plus judge calibration and the pairwise rule."""
from datetime import date

import pytest

from loyaltyml import db
from loyaltyml.copywriting.assistant import Brief, approve, draft_campaign, generate_checked
from loyaltyml.copywriting.calibration import automated_criteria
from loyaltyml.copywriting.judge import CRITERIA, FakeJudge, pairwise
from loyaltyml.copywriting.providers import CopyRequest, FakeCopyModel, compose
from loyaltyml.world import BRINDLEWOOD


def brief(conn, code, key, notes=""):
    offer = conn.execute("SELECT * FROM offers WHERE code = %s", (code,)).fetchone()
    return Brief(key=key, offer=offer, audience="members who visit weekly", channels=["push", "email", "sms"],
                 send_date=date(2026, 8, 24), notes=notes)


@pytest.fixture()
def automated(conn):
    return automated_criteria(conn)


def test_calibration_automates_four_criteria_and_keeps_would_send_human(seeded, automated):
    cal = seeded["calibration"]["criteria"]
    assert set(automated) == set(CRITERIA)
    for c in CRITERIA:
        assert cal[c]["kappa"] >= 0.6, c
    assert cal["would_send"]["kappa"] < 0.6 and not cal["would_send"]["automated"]


def test_holistic_v1_rubric_does_not_calibrate_on_voice(conn):
    r = conn.execute("""SELECT kappa FROM judge_calibrations WHERE rubric_version = 'v1' AND criterion = 'on_voice'
                        ORDER BY id DESC LIMIT 1""").fetchone()
    assert r["kappa"] < 0.6


def test_a_wrong_price_is_caught_and_fixed_on_the_retry(conn, brands, automated):
    with db.tenant(conn, brands["brindlewood"]):
        r = generate_checked(conn, brief(conn, "BW-DRINK1", "t-price"), FakeCopyModel(inject={"wrong_price"}),
                             FakeJudge(), "copy-v3", automated)
    assert len(r["attempts"]) == 2 and r["status"] == "ready"
    assert {f["code"] for f in r["attempts"][0]["failures"]} == {"ungrounded_number"}
    assert r["attempts"][1]["failures"] == []


def test_a_persistent_failure_is_flagged_for_the_marketer(conn, brands, automated):
    with db.tenant(conn, brands["quillfeather"]):
        r = generate_checked(conn, brief(conn, "QF-2OFF15", "t-persist"),
                             FakeCopyModel(inject={"missing_participating"}, persist=True), FakeJudge(), "copy-v3", automated)
    assert r["status"] == "flagged" and len(r["attempts"]) == 2 and not r["checks_passed"]


def test_another_brands_product_raises_an_alert_for_that_brand_only(conn, brands, automated):
    bid = brands["harbor-slice"]
    with db.tenant(conn, bid):
        before = conn.execute("SELECT count(*) AS n FROM alerts").fetchone()["n"]
        r = generate_checked(conn, brief(conn, "HS-KNOTS", "t-cross"), FakeCopyModel(inject={"other_brand_product"}),
                             FakeJudge(), "copy-v3", automated)
        after = conn.execute("SELECT count(*) AS n FROM alerts").fetchone()["n"]
    assert after == before + 1 and r["status"] == "ready"
    with db.tenant(conn, brands["brindlewood"]):
        assert conn.execute("SELECT count(*) AS n FROM alerts WHERE kind = 'cross_brand_product' AND detail->>'brief' = 't-cross'").fetchone()["n"] == 0


def test_retired_items_from_old_campaigns_are_caught(conn, brands, automated):
    with db.tenant(conn, brands["brindlewood"]):
        r = generate_checked(conn, brief(conn, "BW-PASTRY", "t-retired", notes="Members ask about the Pumpkin Loaf, retired."),
                             FakeCopyModel(inject={"retired_item"}), FakeJudge(), "copy-v3", automated)
        kinds = {c["kind"] for c in r["retrieved"]}
    assert "retired_item" in {f["code"] for f in r["attempts"][0]["failures"]}
    assert {"voice_guide", "legal"} <= kinds


def test_judge_scores_only_automated_criteria(conn, brands, automated):
    with db.tenant(conn, brands["brindlewood"]):
        r = generate_checked(conn, brief(conn, "BW-20PCT", "t-judge"), FakeCopyModel(style={"urgency"}), FakeJudge(),
                             "copy-v3", automated)
    assert r["judge"]["no_pressure"]["passed"] is False and "urgency" in r["judge"]["no_pressure"]["reason"]
    assert r["judge"]["would_send"]["automated"] is False and r["judge"]["would_send"]["passed"] is None
    assert r["judge_passed"] is False and r["status"] == "ready"   # style problems go to review, not the flag


def test_drafts_are_stored_and_approval_records_edits(conn, brands, automated):
    with db.tenant(conn, brands["brindlewood"]):
        offer_id = conn.execute("SELECT id FROM offers WHERE code = 'BW-DRINK1'").fetchone()["id"]
        cid = conn.execute("""INSERT INTO campaigns (brand_id, offer_id, audience, channels, send_date)
                              VALUES (app_brand(), %s, 'all members', '{push,email}', '2026-08-24') RETURNING id""",
                           (offer_id,)).fetchone()["id"]
        d = draft_campaign(conn, cid, FakeCopyModel(), FakeJudge(), "copy-v3", automated)
        same = approve(conn, d["draft_id"], d["copy"], "marketer")
        edited = dict(d["copy"])
        edited["push"] = {**edited["push"], "title": edited["push"]["title"] + " today"}
        changed = approve(conn, d["draft_id"], edited, "marketer")
    assert same == {"draft_id": d["draft_id"], "edit_distance": 0, "first_pass": True}
    assert changed["edit_distance"] == len(" today") and changed["first_pass"] is False


def _req(style=()):
    v = {"short": BRINDLEWOOD.short, "signature": list(BRINDLEWOOD.signature), "cta": BRINDLEWOOD.cta,
         "avoid": list(BRINDLEWOOD.avoid), "banned": list(BRINDLEWOOD.banned), "max_exclaims": 1}
    o = {"title": "$1 off any handcrafted drink", "value_phrase": "$1 off any drink", "amount": 1.0, "offer_type": "amount_off",
         "exclusions": None, "items": []}
    req = CopyRequest(key="p", brand_slug="brindlewood", brand_name="Brindlewood Coffee", voice=v, offer=o, audience="all",
                      channels=["push", "email", "sms"], expiry=date(2026, 6, 7), notes="", context=[], prompt_version="copy-v3")
    return compose(req, set(style), set()), o, v


def test_v1_rubric_rewards_length_and_v2_does_not():
    short, o, v = _req()
    padded, _, _ = _req(style={"verbose"})
    j = FakeJudge()
    assert j.score(padded, o, v, "on_voice", "v1").passed and not j.score(short, o, v, "on_voice", "v1").passed
    assert j.score(padded, o, v, "on_voice", "v2").passed and j.score(short, o, v, "on_voice", "v2").passed


def test_pairwise_counts_only_consistent_wins():
    a, o, v = _req()
    b, _, _ = _req(style={"verbose"})
    j = FakeJudge()
    assert j.compare(a, b, o, v) == "first" and j.compare(b, a, o, v) == "first"   # position bias
    assert pairwise(j, a, b, o, v) == "tie"
    worse, _, _ = _req(style={"urgency", "extra_cta", "vague"})
    assert pairwise(j, a, worse, o, v) == "a" and pairwise(j, worse, a, o, v) == "b"
