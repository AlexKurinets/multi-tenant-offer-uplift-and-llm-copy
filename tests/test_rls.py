"""Tenant isolation: row-level security, not application filters, keeps each brand's data to itself."""
import psycopg
import pytest

from loyaltyml import db
from loyaltyml.copywriting.retrieval import retrieve

TENANT_TABLES = ["offers", "catalog_items", "members", "holdout_assignments", "member_weeks", "models", "decisions",
                 "gate_runs", "allocations", "export_batches", "brand_docs", "doc_chunks", "audit_log"]


@pytest.mark.parametrize("table", TENANT_TABLES)
def test_a_tenant_sees_only_its_own_rows(conn, brands, table):
    bid = brands["harbor-slice"]
    expected = conn.execute(f"SELECT count(*) AS n FROM {table} WHERE brand_id = %s", (bid,)).fetchone()["n"]
    with db.tenant(conn, bid):
        r = conn.execute(f"SELECT count(*) AS n, count(*) FILTER (WHERE brand_id <> %s) AS other FROM {table}", (bid,)).fetchone()
    assert r["n"] == expected and r["other"] == 0 and expected > 0


def test_no_tenant_setting_means_no_rows(conn):
    with conn.transaction():
        conn.execute("SET LOCAL ROLE lml_app")
        assert conn.execute("SELECT count(*) AS n FROM members").fetchone()["n"] == 0
        assert conn.execute("SELECT count(*) AS n FROM brands").fetchone()["n"] == 0


def test_writing_another_brands_row_is_refused(conn, brands):
    with pytest.raises(psycopg.errors.InsufficientPrivilege):
        with db.tenant(conn, brands["brindlewood"]):
            conn.execute("INSERT INTO alerts (brand_id, kind, detail) VALUES (%s, 'test', '{}')", (brands["quillfeather"],))


def test_updates_cannot_reach_other_brands(conn, brands):
    with db.tenant(conn, brands["brindlewood"]):
        cur = conn.execute("UPDATE offers SET title = title WHERE brand_id = %s", (brands["quillfeather"],))
        assert cur.rowcount == 0


@pytest.mark.parametrize("sql", ["SELECT count(*) FROM sim.member_traits", "SELECT count(*) FROM judge_labels",
                                 "SELECT count(*) FROM golden_briefs"])
def test_app_role_cannot_read_ground_truth_or_platform_tables(conn, brands, sql):
    with pytest.raises(psycopg.errors.InsufficientPrivilege):
        with db.tenant(conn, brands["brindlewood"]):
            conn.execute(sql)


def test_retrieval_never_crosses_brands(conn, brands):
    with db.tenant(conn, brands["brindlewood"]):
        hits = retrieve(conn, "Large Pepperoni Pizza Garlic Knots pickup", top_k=20)
    assert hits and {h["brand_id"] for h in hits} == {brands["brindlewood"]}


def test_catalog_guard_flags_other_brands_products_without_listing_them(conn, brands):
    with db.tenant(conn, brands["brindlewood"]):
        rows = conn.execute("SELECT * FROM catalog_mentions(%s)", ("A Butter Croissant and a Large Pepperoni Pizza",)).fetchall()
        everything = conn.execute("SELECT * FROM catalog_mentions('')").fetchall()
    got = {r["name"]: r["own_brand"] for r in rows}
    assert got == {"Butter Croissant": True, "Large Pepperoni Pizza": False}
    # only names spelled out in full in the text come back, so the guard cannot be used to list a catalog
    assert everything == []
