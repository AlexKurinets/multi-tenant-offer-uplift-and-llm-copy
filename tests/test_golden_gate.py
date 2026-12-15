"""The golden-set release gate: a better prompt passes, a prompt that drops a legal line fails."""
import pytest

from loyaltyml import db
from loyaltyml.copywriting.golden import gate, run_golden
from loyaltyml.copywriting.judge import FakeJudge
from loyaltyml.copywriting.providers import FakeCopyModel


@pytest.fixture(scope="module")
def runs(seeded):
    with db.connect() as conn:
        out = {v: run_golden(conn, FakeCopyModel(), FakeJudge(), v) for v in ("copy-v2", "copy-v3", "copy-v3-terse")}
        out["gate_v3"] = gate(conn, out["copy-v3"]["run_id"], out["copy-v2"]["run_id"])
        out["gate_terse"] = gate(conn, out["copy-v3-terse"]["run_id"], out["copy-v2"]["run_id"])
    return out


def test_golden_set_covers_the_hard_cases(conn):
    tags = {r["tag"]: r["n"] for r in conn.execute("SELECT tag, count(*) AS n FROM golden_briefs GROUP BY tag").fetchall()}
    assert sum(tags.values()) == 400
    assert {"standard", "bogo_conditions", "exclusions", "retired_item_trap"} <= set(tags)


def test_first_drafts_fail_sometimes_and_the_retry_fixes_them(runs):
    r = runs["copy-v3"]
    assert r["retried"] > 0 and r["hard_pass_rate"] == 1.0


def test_better_prompt_passes_the_gate(runs):
    g = runs["gate_v3"]
    assert g["passed"], g
    assert g["checks"]["judge_non_inferior"]["candidate"] >= g["checks"]["judge_non_inferior"]["incumbent"]


def test_prompt_that_drops_a_legal_line_is_blocked(runs):
    g = runs["gate_terse"]
    assert not g["passed"]
    assert not g["checks"]["hard_checks_all_pass"]["passed"] and g["checks"]["hard_checks_all_pass"]["n_failing"] > 0


def test_eval_runs_do_not_raise_production_alerts(conn, brands):
    for bid in brands.values():
        with db.tenant(conn, bid):
            n = conn.execute("SELECT count(*) AS n FROM alerts WHERE detail->>'brief' LIKE 'golden-%%'").fetchone()["n"]
        assert n == 0
