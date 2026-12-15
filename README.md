# Multi-tenant offer uplift and LLM copy

Two systems on one multi-tenant platform for loyalty programs. The first decides, every week and for every member of every brand, which of the brand's offers to send (or none), within the brand's discount budget. It learns from a randomized 10% exploration slice, proves itself against persistent holdout arms, and only replaces its own model when a doubly robust off-policy estimate says the new one is better. The second drafts campaign copy for brand marketers from each brand's own voice guide, menu and past campaigns, and checks every draft in layers before a person sees it: deterministic checks on every number, product and legal line, an LLM judge used only on the criteria where it agrees with marketers, and a 400-brief golden set that gates every prompt, model or retrieval change.

This is a reference implementation of the architecture behind a platform I built for a mid-sized loyalty and promotions software company whose platform runs the loyalty programs of about 30 restaurant, coffee and convenience chains. The production build is under NDA, so a few integrations are abstracted behind adapters: the warehouse and the weekly schedule are Postgres tables and CLI steps, the messaging platforms are a file export, and the hosted model is a provider interface with a deterministic stand-in. It runs on synthetic data, and every company, place, person, phone number and figure in it is made up.

[![CI](https://github.com/AlexKurinets/multi-tenant-offer-uplift-and-llm-copy/actions/workflows/ci.yml/badge.svg)](https://github.com/AlexKurinets/multi-tenant-offer-uplift-and-llm-copy/actions/workflows/ci.yml)

## Architecture

```mermaid
flowchart LR
  subgraph feed [Loyalty transaction feed]
    T[Weekly visits, margin,<br/>redemptions per member]
  end
  T --> W[(Postgres<br/>member_weeks, decisions,<br/>models, gate_runs)]
  subgraph weekly [Weekly run per brand, as lml_app with app.brand_id set]
    F[Point-in-time features] --> G[Train candidate on explored rows<br/>DR gate against the live model]
    G --> D[Decide: holdout arms, 10% exploration,<br/>budget-priced allocation]
    D --> X[Export to the brand's<br/>messaging platform]
  end
  W --> F
  D --> W
  W --> R[Readout: ML arm vs rules arm,<br/>CUPED, 12 weeks from go-live]
  subgraph copy [Copy assistant]
    Q[Hybrid retrieval<br/>pgvector + full text, RRF] --> M[Copy model<br/>structured output]
    M --> C[Deterministic checks<br/>retry once with the failures]
    C --> J[Judge on calibrated criteria]
  end
  W --> Q
  API[FastAPI<br/>signed token sets the tenant] --> copy
  API --> W
  GS[Golden set, 400 briefs] --> GATE[Release gate for prompt,<br/>model or retrieval changes]
  copy --> GATE
```

| Service | What it is | Host port |
|---|---|---|
| `db` | Postgres 16 with pgvector | 5612 |
| `worker` | Seeds the synthetic platform, replays it week by week through the pipeline, calibrates the judge, then stays up for `docker compose exec worker python -m loyaltyml.cli ...` | |
| `api` | FastAPI for brand users: offers, allocations, gates, readout, campaigns and drafts | 8330 |

## Results on the synthetic platform

Figures from a fresh full-world `docker compose up`: three brands with 40,000, 20,000 and 10,000 loyalty members, replayed week by week from 38 weeks before week 0 (2026-06-01). Holdouts and 10% exploration started at week -16, so each brand had ten weeks of randomized decisions before its first gate. All three first models launched at week 0. Of the 33 weekly candidates after that, one replaced the live model (Harbor Slice, week 8) and 32 were held back, which is what a gate that demands evidence should do with near-identical retrains.

**Holdout readout, 12 weeks from go-live, ML arm against the rules arm** (`loyaltyml readout`):

| | Brindlewood Coffee | Harbor Slice Pizza | Quillfeather Market |
|---|---|---|---|
| Members: ML / rules / no offer | 33,248 / 1,746 / 755 | 16,683 / 844 / 380 | 8,284 / 466 / 167 |
| Margin net of discounts per member, CUPED | +3.7% (95%: +2.1% to +5.4%) | +12.1% (+8.5% to +16.3%) | +9.1% (+5.7% to +12.8%) |
| Same, without CUPED | +2.5% (-0.7% to +5.8%) | +14.0% (+9.2% to +19.2%) | +8.4% (+1.9% to +14.9%) |
| Discount cost per member | -16.9% | -17.0% | -13.1% |
| Redemptions per member | -56.6% | -12.2% | -34.0% |
| Rules offers with no detectable lift over no offer | 24% | 17% | 23% |
| Doubly robust estimate of the live model against the rules, from exploration rows only | +7.9% | +6.3% | -10.1% |

CUPED halves the interval at the largest brand (3.4 points wide against 6.5) without moving the estimate beyond noise, and it is what turns Brindlewood's unadjusted "maybe" into a readable result. In every brand the rules offers that moved nobody were the points multiplier sent to the most frequent visitors. The doubly robust check does not land within a point of the holdout here: it estimates the one-week effect of the current model from 8,000 to 43,000 exploration rows with propensities near 1/7, so it is noisy, and at Quillfeather it points the wrong way. The synthetic lifts are larger than anything I would promise from production, because the synthetic rules are simpler than a real marketing team's and the response function is generous.

**Why the first model failed, on the same members and the same budget** (`loyaltyml ablation --brand brindlewood`, scored against the simulator's ground truth, which production never has):

| Policy | True incremental margin per member-week | Against the rules, % of base margin | Redemption rate | Discount per member-week |
|---|---|---|---|---|
| Business-as-usual rules | $1.38 | | 53% | $0.43 |
| Redemption model trained on the rules period | $0.46 | -19% | 68% (+28% vs rules) | $0.24 |
| Uplift model trained on exploration (live) | $1.66 | +5.8% | 23% | $0.35 |
| Oracle (knows the true response) | $2.16 | +16.3% | 23% | $0.38 |

The redemption model does what it was asked: more redemptions. It gets them by sending points multipliers to members who come in every day anyway. The uplift model closes about a third of the gap between the rules and the oracle.

**Judge calibration against 600 labelled drafts** (`loyaltyml calibrate-judge`):

| Criterion | Cohen's kappa, rubric v1 | Cohen's kappa, rubric v2 | Automated |
|---|---|---|---|
| on_voice | 0.20 | 0.74 | yes, on v2 |
| offer_clarity | 0.83 | 0.83 | yes |
| one_cta | 0.82 | 0.82 | yes |
| no_pressure | 0.86 | 0.86 | yes |
| would_send | 0.22 | 0.57 | no, stays with the marketer |

The labels are synthetic: each draft carries known problems and the "marketer" labels follow them with 5-10% disagreement, plus one thing a marketer notices and the heuristic judge cannot (a line lifted from an old campaign). So the kappas show the mechanism, not how good any real model is. Rubric v1's on-voice check rewarded long copy, and that alone took it to 0.20.

**Golden-set gate, 400 briefs** (`loyaltyml golden-gate`):

| | copy-v2 (incumbent) | copy-v3 | copy-v3-terse |
|---|---|---|---|
| Briefs passing every hard check after the retry | 100% | 100% | 97% (12 briefs) |
| Briefs whose first draft failed a check | 48 | 45 | 49 |
| Judge pass rate on the automated criteria | 79.0% | 92.0% | 76.5% |
| Gate against copy-v2 | | passes: +13.0 points, 90% interval +9.0 to +17.0 | blocked: hard checks, and -2.5 points (interval -7.5 to +2.3) |

With the deterministic stand-in model, latency is milliseconds and cost per draft is estimated from prompt size at Claude Opus 5.5 prices (about $0.007 against a $0.04 budget), so those two checks only bite with a live provider.

## Design decisions

**Arms come from a salted hash, not a table someone can edit.** `decisioning/holdout.py` buckets each member by SHA-256 of the brand's salt, the member key and the year's label: 5% stay on the business-as-usual rules, 2% get no offers at all, the rest are the ML arm, and the label changes each January so nobody is held out forever. A second hash per week decides whether an ML-arm decision is one of the 10% drawn uniformly from the eligible offers, and which offer it drew, so every randomized decision and its propensity (1 / number of eligible options, logged in `decisions.propensity`) can be recomputed in an audit.

**Only randomized decisions train the model.** The uplift model in `decisioning/models.py` is a LightGBM S-learner of 28-day gross margin net of discounts with the offer as a categorical feature, plus a redemption classifier that prices each offer's expected discount. Both train on explored rows only, with the features logged at decision time (`decisions.features`), because on historical decisions the offer a member got depends on who they are. `decisioning/ablation.py` shows what happens otherwise: a redemption model fit to the rules period sends offers to the members most likely to redeem them, who are the members who would have come in anyway.

**The budget has a price.** `decisioning/policies.py::allocate` gives each member argmax over eligible options of (incremental margin - lambda x expected discount), with no offer scoring zero, and bisects lambda until expected spend fits the brand's weekly budget (85% of what its rules spent per member-week). Lambda is the margin a discount dollar has to earn, so the last offers to go are the ones that buy the least.

**A new model replaces the live one only if it beats it off-policy.** `decisioning/pipeline.py::gate_candidate` holds out the most recent three weeks of matured exploration rows, trains the candidate on everything explored before them, and scores candidate and incumbent on the held-out rows with the doubly robust estimator in `decisioning/ope.py`. Because the propensities are exact, the estimate is unbiased whatever the reward model; the reward model only narrows it. A candidate replaces the live model only when the lower bound of the 90% paired bootstrap interval of (candidate - incumbent) is above zero. A brand's first model is a launch rather than a replacement: its incumbent is the rules, and it goes live unless the same interval says it is worse than the rules (upper bound below zero). The holdout readout, not the gate, is what judges the launch.

**The readout is the 12 weeks from go-live, CUPED-adjusted.** `decisioning/readout.py` compares each member's margin net of discounts over the window, ML arm against rules arm, after subtracting theta x (pre-period margin - mean), where the pre-period is the 8 weeks before holdouts existed. The interval resamples members within each arm. Because the rules choice is logged for every member, including the no-offer arm, the readout can also say which rules segments moved visits at all.

**Tenant isolation lives in the database.** Every tenant table has a row-level security policy on `brand_id = app.brand_id` (`db/schema.sql`), and application code runs as `lml_app`, which owns nothing and cannot bypass it. `db.tenant()` sets the role and the brand with `SET LOCAL` inside one transaction, so a pooled connection cannot carry one brand's context into the next request, and the API takes the brand only from a signed token (`auth.py`). Retrieval and feature queries carry no brand filter of their own: if one is wrong, it still cannot return another brand's rows. Postgres refuses `COPY FROM` for roles under RLS, so tenant-scoped bulk writes go through `INSERT ... SELECT FROM unnest(...)` (`db.insert_arrays`). Models are per brand; one brand's data never trains another brand's model.

**Copy never sees a member.** `copywriting/assistant.py` drafts per campaign from the offer record and the brand's documents. Personal touches are merge tags the messaging platform fills at send time, so the prompt has nothing about any loyalty member in it, and `tests/test_anthropic_provider.py` checks the request for member fields.

**Checks before judgment.** `copywriting/checks.py` runs on every draft: structure, channel lengths, the expiry date, "at participating locations", the SMS opt-out line, the offer's exclusions word for word, the brand's banned phrases, every price, percentage, multiplier and date against the offer record, and every product name against the brand's current menu. The menu check calls `catalog_mentions()`, a security-definer function that returns only names already spelled out in the text, so it can flag another brand's product without giving the tenant role the other catalogs. A failed draft is retried once with the failure list; a second failure goes to the marketer flagged, and a cross-brand product raises an alert.

**The judge is trusted one criterion at a time.** `copywriting/judge.py` scores on-voice, offer clarity, one call to action and no pressure as separate pass/fail questions with a quoted reason. `copywriting/calibration.py` measures Cohen's kappa against 600 marketer-labelled drafts and automates a criterion only at kappa >= 0.6; "would you send it" is measured too and stays with people. Rubric v1 asked for on-voice as one overall question and rewarded long copy; v2 splits it into sub-checks. Pairwise comparisons run in both orders and count only consistent wins, because a judge that prefers whatever it read first will otherwise pick winners by position.

**Every prompt, model or retrieval change goes through the golden set.** `copywriting/golden.py` runs 400 briefs, including buy-one-get-one terms, items that left the menu and offers with exclusions. A candidate passes only if every brief passes the hard checks after the retry, its judge pass rate is non-inferior to the incumbent's (lower bound of the 90% paired bootstrap interval above -2 points), p95 latency is under 8 seconds and cost per draft is within budget.

## Running it

```bash
docker compose up -d --build --wait     # the full world takes about 8 minutes to replay; LML_WORLD=small about 2
```

Host ports default to 5612 and 8330; override with `LML_DB_PORT` and `LML_API_PORT`. Then:

```bash
# the platform at a glance: members, last decision week, live model, budget per brand
docker compose exec worker python -m loyaltyml.cli status

# the holdout readout, the weekly gate history and the naive-model ablation
docker compose exec worker python -m loyaltyml.cli readout --brand brindlewood
docker compose exec worker python -m loyaltyml.cli gates --brand harbor-slice
docker compose exec worker python -m loyaltyml.cli ablation --brand brindlewood

# judge calibration and the golden-set release gate (the second command exits 1: copy-v3-terse drops a legal line)
docker compose exec worker python -m loyaltyml.cli calibrate-judge
docker compose exec worker python -m loyaltyml.cli golden-gate --candidate copy-v3 --incumbent copy-v2
docker compose exec worker python -m loyaltyml.cli golden-gate --candidate copy-v3-terse --incumbent copy-v2

# draft a campaign from the command line, then run the next week of the pipeline
docker compose exec worker python -m loyaltyml.cli draft --brand harbor-slice --offer HS-BOGO --audience "app users who order ahead"
docker compose exec worker python -m loyaltyml.cli run-week
```

The API takes a signed bearer token per brand:

```bash
TOKEN=$(docker compose exec -T api python -m loyaltyml.cli token --brand brindlewood)
curl -s -H "Authorization: Bearer $TOKEN" http://localhost:8330/v1/offers
curl -s -H "Authorization: Bearer $TOKEN" -H 'content-type: application/json' \
  -d '{"offer_code":"BW-WINBACK","audience":"members who have not visited in a month","channels":["push","email","sms"]}' \
  http://localhost:8330/v1/campaigns
curl -s -H "Authorization: Bearer $TOKEN" http://localhost:8330/v1/readout
```

A token for another brand gets a 404 for the draft that call created; the row is invisible to it. `scripts/smoke.sh` runs every command in this section against a running stack, and CI runs it on the small world.

**With a live model.** Set `LML_COPY_PROVIDER=anthropic` and `LML_JUDGE_PROVIDER=anthropic` and provide credentials (`ANTHROPIC_API_KEY`). Copy uses `claude-opus-5-5` and the judge `claude-sonnet-5-5` by default (`LML_COPY_MODEL`, `LML_JUDGE_MODEL`), both with structured outputs constrained to the channel or verdict schema. Live calls were not part of CI; the request shape is tested against a stand-in client.

**Without Docker.** Python 3.12, a Postgres 16 with pgvector, then `pip install -r requirements.txt`, `export LML_DATABASE_URL=...` and `PYTHONPATH=src python -m loyaltyml.cli seed --world small`.

## Tests

```bash
docker run -d --name lml-testdb -e POSTGRES_USER=lml -e POSTGRES_PASSWORD=lml -e POSTGRES_DB=lml_test -p 5613:5432 pgvector/pgvector:pg16
TEST_DATABASE_URL=postgresql://lml:lml@localhost:5613/lml_test python -m pytest -q
```

92 tests against a real Postgres. The session seeds the small world and replays it through the pipeline once (about two minutes in a Linux container), then checks: arm shares and persistence, exploration logging and propensities, budgets, the gate rule, point-in-time features, exports, row-level security on every tenant table (reads, writes, updates, the ground-truth and platform tables), retrieval scoping, the doubly robust estimator against known answers, CUPED and the bootstrap, each deterministic check, retry and flagging, cross-brand alerts, judge calibration and the pairwise rule, the golden-set gate, the API with tokens, and the live providers' request shape.

## Layout

```
db/schema.sql                    tables, row-level security, lml_app, catalog_mentions()
src/loyaltyml/
  params.py                      every design parameter (arm shares, exploration, gate, readout, limits)
  db.py  auth.py  api.py  cli.py  seed.py  world.py  config.py
  decisioning/                   features, holdout, policies, models, ope, pipeline, readout, ablation, export
  copywriting/                   embed, docs, retrieval, checks, providers, judge, calibration, assistant, golden, seeding
  sim/                           ground-truth response and the transaction feed stand-in
tests/                           pytest against Postgres
scripts/smoke.sh                 every README command against a running stack
```

## What is deliberately left out

The warehouse (Snowflake with dbt models in production) is Postgres here, and the weekly schedule (Dagster) is CLI steps the replay calls in order. Braze and Klaviyo calls are a file export with each platform's payload shape. Claude on Amazon Bedrock is a provider interface with a deterministic stand-in and an optional Anthropic API provider. The send-level A/B that compared generated copy with marketers' copy needs real sends and real clicks, so only its ingredients are here (first-pass approval and edit distance from `approve()`). Single sign-on, per-brand encryption keys, model drift monitoring and dashboards are out of scope.

MIT, Alex Kurinets.
