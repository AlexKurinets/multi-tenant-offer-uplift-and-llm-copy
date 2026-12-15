"""loyaltyml command line: the weekly pipeline steps and the evaluation jobs."""
from __future__ import annotations

import argparse
import json
import sys
from datetime import date

from . import db
from .auth import make_token
from .config import settings


def _print(obj) -> None:
    print(json.dumps(obj, indent=2, default=str))


def _brand_ids(conn, slug: str | None) -> list[tuple[int, str]]:
    rows = conn.execute("SELECT id, slug FROM brands ORDER BY id").fetchall()
    if slug:
        rows = [r for r in rows if r["slug"] == slug]
        if not rows:
            sys.exit(f"unknown brand {slug}")
    return [(r["id"], r["slug"]) for r in rows]


def cmd_init_db(args) -> None:
    with db.connect() as conn:
        db.apply_schema(conn)
    print("schema applied")


def cmd_seed(args) -> None:
    from .seed import seed
    with db.connect() as conn:
        if args.if_empty:
            exists = conn.execute("SELECT to_regclass('public.brands') IS NOT NULL AS t").fetchone()["t"]
            if exists and conn.execute("SELECT count(*) AS n FROM readouts").fetchone()["n"] > 0:
                print("already seeded; skipping")
                return
        _print(seed(conn, world=args.world or settings().world, through_week=args.through))


def cmd_run_week(args) -> None:
    """Run the next week (or --week) for every brand: retrain and gate, decide, export, then the simulated feed."""
    from .decisioning.pipeline import run_week
    from .sim.feed import BrandSim
    with db.connect() as conn:
        week = args.week
        if week is None:
            week = conn.execute("SELECT max(week) + 1 AS w FROM member_weeks").fetchone()["w"]
        out = []
        for bid, slug in _brand_ids(conn, args.brand):
            res = run_week(conn, bid, week)
            BrandSim.load(conn, bid).simulate_week(conn, week)
            res["brand"] = slug
            out.append(res)
        _print(out)


def cmd_readout(args) -> None:
    from .decisioning.readout import readout
    with db.connect() as conn:
        out = []
        for bid, slug in _brand_ids(conn, args.brand):
            with db.tenant(conn, bid):
                out.append(readout(conn, as_of_week=args.as_of))
        _print(out)


def cmd_ablation(args) -> None:
    from .decisioning.ablation import run_ablation
    with db.connect() as conn:
        _print([run_ablation(conn, bid, args.week) for bid, _ in _brand_ids(conn, args.brand)])


def cmd_gates(args) -> None:
    with db.connect() as conn:
        out = {}
        for bid, slug in _brand_ids(conn, args.brand):
            with db.tenant(conn, bid):
                out[slug] = conn.execute(
                    """SELECT week, candidate_version, incumbent, n_eval_rows, round(diff::numeric, 3) AS diff,
                              round(ci_low::numeric, 3) AS ci_low, round(ci_high::numeric, 3) AS ci_high, promoted
                         FROM gate_runs ORDER BY week""").fetchall()
        _print(out)


def cmd_calibrate(args) -> None:
    from .copywriting.calibration import calibrate
    from .copywriting.judge import make_judge
    s = settings()
    with db.connect() as conn:
        _print(calibrate(conn, make_judge(s.judge_provider, s.judge_model), rubric=args.rubric))


def cmd_golden_gate(args) -> None:
    from .copywriting.golden import gate, run_golden
    from .copywriting.judge import make_judge
    from .copywriting.providers import make_copy_model
    s = settings()
    with db.connect() as conn:
        judge = make_judge(s.judge_provider, s.judge_model)
        model = make_copy_model(s.copy_provider, s.copy_model)
        runs = {}
        for version in (args.incumbent, args.candidate):
            r = run_golden(conn, model, judge, version)
            runs[version] = r
        res = gate(conn, runs[args.candidate]["run_id"], runs[args.incumbent]["run_id"])
        _print({"runs": runs, "gate": res})
        if not res["passed"]:
            sys.exit(1)


def cmd_draft(args) -> None:
    from .copywriting.assistant import draft_campaign
    from .copywriting.calibration import automated_criteria
    from .copywriting.judge import make_judge
    from .copywriting.providers import make_copy_model
    s = settings()
    with db.connect() as conn:
        automated = automated_criteria(conn)
        (bid, _), = _brand_ids(conn, args.brand)
        with db.tenant(conn, bid):
            offer = conn.execute("SELECT id FROM offers WHERE code = %s", (args.offer,)).fetchone()
            if offer is None:
                sys.exit(f"unknown offer {args.offer}")
            cid = conn.execute(
                """INSERT INTO campaigns (brand_id, offer_id, audience, channels, send_date, notes)
                   VALUES (app_brand(), %s, %s, %s, %s, %s) RETURNING id""",
                (offer["id"], args.audience, args.channels.split(","), date.fromisoformat(args.send_date), args.notes)).fetchone()["id"]
            _print(draft_campaign(conn, cid, make_copy_model(s.copy_provider, s.copy_model),
                                  make_judge(s.judge_provider, s.judge_model), s.prompt_version, automated))


def cmd_token(args) -> None:
    with db.connect() as conn:
        (bid, _), = _brand_ids(conn, args.brand)
    print(make_token(bid, settings().token_secret, ttl_s=args.ttl))


def cmd_status(args) -> None:
    with db.connect() as conn:
        out = []
        for bid, slug in _brand_ids(conn, None):
            with db.tenant(conn, bid):
                live = conn.execute("SELECT version FROM models WHERE kind = 'uplift' AND status = 'live' ORDER BY id DESC LIMIT 1").fetchone()
                last = conn.execute("SELECT max(week) AS w FROM decisions").fetchone()["w"]
                members = conn.execute("SELECT count(*) AS n FROM members").fetchone()["n"]
                b = conn.execute("SELECT budget_per_member FROM brands WHERE id = app_brand()").fetchone()
            out.append({"brand": slug, "members": members, "last_decision_week": last,
                        "live_model": live["version"] if live else None, "budget_per_member": b["budget_per_member"]})
        _print(out)


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(prog="loyaltyml")
    sub = p.add_subparsers(dest="cmd", required=True)
    sub.add_parser("init-db").set_defaults(fn=cmd_init_db)
    s = sub.add_parser("seed"); s.add_argument("--world", choices=["full", "small"]); s.add_argument("--through", type=int, default=None)
    s.add_argument("--if-empty", action="store_true", help="skip if a previous seed completed"); s.set_defaults(fn=cmd_seed)
    s = sub.add_parser("run-week"); s.add_argument("--week", type=int); s.add_argument("--brand"); s.set_defaults(fn=cmd_run_week)
    s = sub.add_parser("readout"); s.add_argument("--brand"); s.add_argument("--as-of", type=int, default=None); s.set_defaults(fn=cmd_readout)
    s = sub.add_parser("ablation"); s.add_argument("--brand"); s.add_argument("--week", type=int, default=None); s.set_defaults(fn=cmd_ablation)
    s = sub.add_parser("gates"); s.add_argument("--brand"); s.set_defaults(fn=cmd_gates)
    s = sub.add_parser("calibrate-judge"); s.add_argument("--rubric", default="v2", choices=["v1", "v2"]); s.set_defaults(fn=cmd_calibrate)
    s = sub.add_parser("golden-gate"); s.add_argument("--candidate", required=True); s.add_argument("--incumbent", required=True); s.set_defaults(fn=cmd_golden_gate)
    s = sub.add_parser("draft"); s.add_argument("--brand", required=True); s.add_argument("--offer", required=True)
    s.add_argument("--audience", default="all members"); s.add_argument("--channels", default="push,email,sms")
    s.add_argument("--send-date", default="2026-08-24"); s.add_argument("--notes", default=""); s.set_defaults(fn=cmd_draft)
    s = sub.add_parser("token"); s.add_argument("--brand", required=True); s.add_argument("--ttl", type=int, default=3600); s.set_defaults(fn=cmd_token)
    sub.add_parser("status").set_defaults(fn=cmd_status)
    args = p.parse_args(argv)
    args.fn(args)


if __name__ == "__main__":
    main()
