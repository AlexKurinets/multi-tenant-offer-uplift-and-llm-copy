"""The weekly pipeline on the seeded small world: arms, exploration logging, budgets, the gate, point-in-time features."""
import json
from pathlib import Path

import pytest

from loyaltyml import db
from loyaltyml.decisioning.features import member_features
from loyaltyml.params import PROGRAM_START, READOUT_START, holdout_label


def last_week(conn):
    return conn.execute("SELECT max(week) AS w FROM member_weeks").fetchone()["w"]


def test_holdout_shares_on_the_platform(conn):
    rows = conn.execute("SELECT arm, count(*) AS n FROM holdout_assignments WHERE label = %s GROUP BY arm",
                        (holdout_label(READOUT_START),)).fetchall()
    n = {r["arm"]: r["n"] for r in rows}
    total = sum(n.values())
    assert abs(n["rules"] / total - 0.05) < 0.012
    assert abs(n["no_offer"] / total - 0.02) < 0.008
    one_each = conn.execute("SELECT count(*) AS n FROM (SELECT member_id FROM holdout_assignments GROUP BY member_id, label HAVING count(*) > 1) x").fetchone()
    assert one_each["n"] == 0


def test_arms_get_the_right_treatment(conn):
    r = conn.execute(
        """SELECT count(*) FILTER (WHERE arm = 'no_offer' AND offer_id IS NOT NULL) AS no_offer_sent,
                  count(*) FILTER (WHERE arm = 'rules' AND offer_id IS DISTINCT FROM rules_offer_id) AS rules_off_script,
                  count(*) FILTER (WHERE arm = 'pre_program' AND week >= %s) AS pre_after_start
             FROM decisions""", (PROGRAM_START,)).fetchone()
    assert r == {"no_offer_sent": 0, "rules_off_script": 0, "pre_after_start": 0}


def test_exploration_is_logged_with_exact_propensities(conn):
    r = conn.execute(
        """SELECT avg(explored::int) FILTER (WHERE arm = 'ml')::float AS share,
                  count(*) FILTER (WHERE explored AND (features IS NULL OR propensity IS NULL)) AS missing,
                  count(*) FILTER (WHERE NOT explored AND features IS NOT NULL) AS extra
             FROM decisions WHERE week >= %s""", (PROGRAM_START,)).fetchone()
    assert abs(r["share"] - 0.10) < 0.01 and r["missing"] == 0 and r["extra"] == 0
    # propensity is 1 / (eligible offers + 1) and every option, including no offer, gets drawn
    props = conn.execute("SELECT DISTINCT round((1 / propensity)::numeric) AS k FROM decisions WHERE explored").fetchall()
    assert {int(p["k"]) for p in props} <= set(range(2, 10))
    none = conn.execute("SELECT count(*) AS n FROM decisions WHERE explored AND offer_id IS NULL").fetchone()["n"]
    assert none > 0


def test_model_weeks_stay_within_budget(conn):
    rows = conn.execute("SELECT * FROM allocations WHERE policy LIKE 'model:%'").fetchall()
    assert rows, "no week ran a promoted model"
    assert all(r["expected_spend"] <= r["budget"] * (1 + 1e-6) for r in rows)


def test_gate_runs_follow_the_rule(conn, brands):
    for bid in brands.values():
        with db.tenant(conn, bid):
            runs = conn.execute("SELECT * FROM gate_runs ORDER BY week").fetchall()
            live = conn.execute("SELECT count(*) AS n FROM models WHERE kind = 'uplift' AND status = 'live'").fetchone()["n"]
        assert len(runs) == last_week(conn) - READOUT_START + 1
        for r in runs:   # launch vs the rules: not worse (upper bound > 0); replacement: better (lower bound > 0)
            assert r["promoted"] == (r["ci_high"] > 0 if r["incumbent"] == "rules" else r["ci_low"] > 0), r
        assert live == (1 if any(r["promoted"] for r in runs) else 0)
        first = runs[0]
        assert first["incumbent"] == "rules" and first["n_eval_rows"] > 200


def test_features_are_point_in_time(conn, brands):
    bid = brands["brindlewood"]
    with db.tenant(conn, bid):
        f = member_features(conn, 5)
        mid = int(f.index[f["visits_12w"] > 5][0])
        rows = conn.execute("SELECT week, visits FROM member_weeks WHERE member_id = %s AND week BETWEEN -7 AND 5", (mid,)).fetchall()
    v = {r["week"]: r["visits"] for r in rows}
    assert f.loc[mid, "visits_4w"] == sum(v.get(w, 0) for w in range(1, 5))
    assert f.loc[mid, "visits_12w"] == sum(v.get(w, 0) for w in range(-7, 5))


def test_exports_match_the_decisions(conn, brands):
    last = last_week(conn)
    with db.tenant(conn, brands["harbor-slice"]):
        batch = conn.execute("SELECT * FROM export_batches WHERE week = %s", (last,)).fetchone()
        sent = conn.execute("SELECT count(*) AS n FROM decisions WHERE week = %s AND offer_id IS NOT NULL", (last,)).fetchone()["n"]
    lines = Path(batch["path"]).read_text().splitlines()
    assert batch["platform"] == "klaviyo" and len(lines) == batch["n_rows"] == sent
    first = json.loads(lines[0])
    assert first["type"] == "profile" and "weekly_offer_code" in first["attributes"]["properties"]


@pytest.mark.parametrize("slug", ["brindlewood", "quillfeather"])
def test_braze_shape(conn, brands, slug):
    with db.tenant(conn, brands[slug]):
        batch = conn.execute("SELECT * FROM export_batches ORDER BY week DESC LIMIT 1").fetchone()
    first = json.loads(Path(batch["path"]).read_text().splitlines()[0])
    assert batch["platform"] == "braze" and set(first) == {"external_id", "attributes"}
