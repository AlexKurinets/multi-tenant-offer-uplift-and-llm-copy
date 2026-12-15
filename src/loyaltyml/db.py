"""Postgres helpers: connections, schema, and the tenant transaction every application path runs inside."""
from __future__ import annotations

from contextlib import contextmanager
from pathlib import Path
from typing import Iterator

import psycopg
from psycopg.rows import dict_row

from .config import settings

SCHEMA = Path(__file__).resolve().parents[2] / "db" / "schema.sql"
if not SCHEMA.exists():  # running from an installed package inside the image
    SCHEMA = Path("/app/db/schema.sql")

TABLES = ["gate_decisions", "eval_results", "eval_runs", "golden_briefs", "judge_calibrations", "judge_labels",
          "audit_log", "alerts", "drafts", "campaigns", "doc_chunks", "brand_docs", "readouts", "export_batches",
          "allocations", "gate_runs", "decisions", "models", "member_weeks", "holdout_assignments", "members",
          "catalog_items", "offers", "brands"]


def connect(url: str | None = None) -> psycopg.Connection:
    return psycopg.connect(url or settings().database_url, row_factory=dict_row, autocommit=True,
                           prepare_threshold=None)


def apply_schema(conn: psycopg.Connection) -> None:
    conn.execute(SCHEMA.read_text(encoding="utf-8"), prepare=False)


def reset(conn: psycopg.Connection) -> None:
    for t in TABLES:
        conn.execute(f"DROP TABLE IF EXISTS {t} CASCADE")
    conn.execute("DROP SCHEMA IF EXISTS sim CASCADE")
    apply_schema(conn)


@contextmanager
def tenant(conn: psycopg.Connection, brand_id: int) -> Iterator[psycopg.Connection]:
    """Run a block as lml_app with app.brand_id set, both local to one transaction.

    RLS then scopes every statement to the brand, so application queries carry no brand filter of their own
    and a pooled connection cannot leak one tenant's context into the next request.
    """
    with conn.transaction():
        conn.execute("SET LOCAL ROLE lml_app")
        conn.execute("SELECT set_config('app.brand_id', %s, true)", (str(int(brand_id)),))
        yield conn


def insert_arrays(conn: psycopg.Connection, table: str, columns: list[tuple[str, str]], arrays: list,
                  casts: dict[str, str] | None = None) -> None:
    """Bulk insert through unnest() of typed arrays.

    COPY FROM is refused for roles under row-level security, so tenant-scoped bulk writes use one INSERT ...
    SELECT FROM unnest(...) statement instead; the policy's WITH CHECK still applies to every row. A column
    whose values are themselves arrays travels as text and is cast back (unnest would flatten a 2-D array).
    """
    casts = casts or {}
    names = [c for c, _ in columns]
    alias = [f"c{i}" for i in range(len(columns))]
    params = ", ".join(f"%s::{t}[]" for _, t in columns)
    select = ", ".join(f"{a}::{casts[n]}" if n in casts else a for a, n in zip(alias, names))
    conn.execute(f"INSERT INTO {table} ({', '.join(names)}) SELECT {select} FROM unnest({params}) AS u({', '.join(alias)})",
                 [list(a) for a in arrays])


def copy_rows(conn: psycopg.Connection, table: str, columns: list[str], rows) -> None:
    with conn.cursor() as cur:
        with cur.copy(f"COPY {table} ({', '.join(columns)}) FROM STDIN") as cp:
            for r in rows:
                cp.write_row(r)
