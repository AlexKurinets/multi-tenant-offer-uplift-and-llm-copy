"""The holdout readout and the naive-model ablation on the seeded small world."""
import pytest

from loyaltyml import db
from loyaltyml.decisioning.ablation import run_ablation
from loyaltyml.decisioning.readout import readout


@pytest.fixture(scope="module")
def readouts(seeded):
    out = {}
    with db.connect() as conn:
        for b in conn.execute("SELECT id, slug FROM brands").fetchall():
            with db.tenant(conn, b["id"]):
                out[b["slug"]] = readout(conn)
    return out


@pytest.fixture(scope="module")
def ablation(seeded):
    with db.connect() as conn:
        bid = conn.execute("SELECT id FROM brands WHERE slug = 'brindlewood'").fetchone()["id"]
        return run_ablation(conn, bid)


def test_readout_shape_and_population(readouts):
    for slug, r in readouts.items():
        m = r["members"]
        assert m["ml"] > 10 * m["rules"] > 0 and m["no_offer"] > 0, slug
        c = r["ml_vs_rules"]["margin_cuped"]
        assert c["ci_low"] <= c["lift"] <= c["ci_high"]
        assert r["pre_period"] == [-24, -17]
        w = r["window"]
        if w["model_live"]:
            assert w["start"] == w["go_live_week"] and w["weeks"] <= 12
            assert w["complete"] or w["end"] == 23        # only the MAX_WEEK cap can cut a window short


def test_cuped_narrows_every_brands_interval(readouts):
    for slug, r in readouts.items():
        assert r["theta"] > 0, slug
        assert r["ci_width_cuped"] < r["ci_width_unadjusted"], slug


def test_ml_arm_spends_less_on_discounts_than_the_rules(readouts):
    for slug, r in readouts.items():
        assert r["ml_vs_rules"]["discount_cost"]["lift"] < 0, slug


def test_rules_segments_compare_like_with_like(readouts):
    seg = readouts["brindlewood"]["rules_offers_without_lift"]
    assert 0 <= seg["share_of_rules_offers_without_detectable_lift"] <= 1
    assert "BW-2XPTS" in seg["segments"] and "BW-WINBACK" in seg["segments"]


def test_readout_is_stored_for_the_api(conn, brands, readouts):
    with db.tenant(conn, brands["quillfeather"]):
        assert conn.execute("SELECT count(*) AS n FROM readouts").fetchone()["n"] >= 1


def test_naive_redemption_model_chases_redeemers_not_margin(ablation):
    p = ablation["policies"]
    naive, uplift, rules, oracle = (p["naive_redemption_model"], p["uplift_model"], p["rules"], p["oracle"])
    assert naive["true_redemption_rate"] > rules["true_redemption_rate"] > uplift["true_redemption_rate"]
    assert naive["true_incremental_margin_per_member_week"] < rules["true_incremental_margin_per_member_week"]
    assert naive["true_incremental_margin_per_member_week"] < uplift["true_incremental_margin_per_member_week"]
    assert oracle["true_incremental_margin_per_member_week"] >= uplift["true_incremental_margin_per_member_week"]
    # Whether the uplift model beats the rules depends on how much exploration data it had. In this 6,000-member
    # test world it is about even; the full-world figures are in the README.


def test_ablation_uses_the_same_budget_for_every_model_policy(ablation):
    budget = ablation["budget_per_member"]
    for name in ("naive_redemption_model", "uplift_model", "oracle"):
        assert ablation["policies"][name]["true_discount_cost_per_member_week"] <= budget * 1.25, name
