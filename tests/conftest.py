"""Fixtures: a real Postgres (pgvector) seeded once per session with the small world, replayed through week 11.

Set TEST_DATABASE_URL to a throwaway database; the suite drops and recreates every table in it.
"""
import os
import tempfile

import pytest

TEST_DB = os.environ.get("TEST_DATABASE_URL", "postgresql://lml:lml@localhost:5613/lml_test")
os.environ["LML_DATABASE_URL"] = TEST_DB
os.environ["LML_EXPORT_DIR"] = tempfile.mkdtemp(prefix="lml-exports-")
os.environ.setdefault("LML_TOKEN_SECRET", "test-secret")
for k in ("LML_COPY_PROVIDER", "LML_JUDGE_PROVIDER", "LML_PROMPT_VERSION"):
    os.environ.pop(k, None)

from loyaltyml import db  # noqa: E402


@pytest.fixture(scope="session")
def seeded():
    from loyaltyml.copywriting.calibration import calibrate
    from loyaltyml.copywriting.judge import FakeJudge
    from loyaltyml.seed import seed
    with db.connect(TEST_DB) as conn:
        reuse = os.environ.get("LML_TEST_REUSE_SEED") == "1" and conn.execute(
            "SELECT to_regclass('public.gate_runs') IS NOT NULL AS t").fetchone()["t"]
        if not reuse:   # local iteration only: LML_TEST_REUSE_SEED=1 keeps the previous session's replay
            seed(conn, world="small", log=lambda m: None)
        calibrate(conn, FakeJudge(), rubric="v1")
        cal = calibrate(conn, FakeJudge(), rubric="v2")
    return {"calibration": cal}


@pytest.fixture()
def conn(seeded):
    c = db.connect(TEST_DB)
    yield c
    c.close()


@pytest.fixture()
def brands(conn):
    return {r["slug"]: r["id"] for r in conn.execute("SELECT id, slug FROM brands").fetchall()}
