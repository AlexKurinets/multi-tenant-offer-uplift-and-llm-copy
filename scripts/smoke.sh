#!/usr/bin/env bash
# Runs every command block the README documents against a running stack (docker compose up -d --wait).
set -euo pipefail
API="http://localhost:${LML_API_PORT:-8330}"
tmp=$(mktemp -d)
pass() { echo "ok   $1"; }
lml() { docker compose exec -T worker python -m loyaltyml.cli "$@"; }

curl -fsS "$API/health" > "$tmp/health.json"
grep -q '"brands":3' "$tmp/health.json" && pass "API is up with three brands"

lml status > "$tmp/status.json"
grep -q '"live_model": "uplift-w' "$tmp/status.json" && pass "status shows a live model"

TOKEN=$(docker compose exec -T api python -m loyaltyml.cli token --brand brindlewood | tr -d '\r')
OTHER=$(docker compose exec -T api python -m loyaltyml.cli token --brand quillfeather | tr -d '\r')
AUTH="Authorization: Bearer $TOKEN"

curl -fsS -H "$AUTH" "$API/v1/offers" > "$tmp/offers.json"
grep -q '"code":"BW-WINBACK"' "$tmp/offers.json" && ! grep -q '"code":"HS-' "$tmp/offers.json" && pass "offers are the caller's own"

code=$(curl -s -o /dev/null -w '%{http_code}' "$API/v1/offers")
[ "$code" = "401" ] && pass "no token, no data"

curl -fsS -H "$AUTH" -H 'content-type: application/json' \
  -d '{"offer_code":"BW-WINBACK","audience":"members who have not visited in a month","channels":["push","email","sms"]}' \
  "$API/v1/campaigns" > "$tmp/campaign.json"
grep -q '"status":"ready"' "$tmp/campaign.json" && grep -q 'Reply STOP to opt out' "$tmp/campaign.json" && pass "campaign drafted and checked"
DRAFT=$(grep -o '"draft_id":[0-9]*' "$tmp/campaign.json" | head -1 | cut -d: -f2)

code=$(curl -s -o /dev/null -w '%{http_code}' -H "Authorization: Bearer $OTHER" "$API/v1/drafts/$DRAFT")
[ "$code" = "404" ] && pass "another brand cannot see draft $DRAFT"

curl -fsS -H "$AUTH" "$API/v1/readout" > "$tmp/readout_api.json"
grep -q '"margin_cuped"' "$tmp/readout_api.json" && pass "readout served over the API"

lml readout --brand brindlewood > "$tmp/readout.json"
grep -q '"go_live_week"' "$tmp/readout.json" && grep -q '"ci_width_cuped"' "$tmp/readout.json" && pass "loyaltyml readout"

lml gates --brand harbor-slice > "$tmp/gates.json"
grep -q '"incumbent": "rules"' "$tmp/gates.json" && pass "loyaltyml gates"

lml ablation --brand brindlewood > "$tmp/ablation.json"
grep -q '"naive_redemption_model"' "$tmp/ablation.json" && grep -q '"oracle"' "$tmp/ablation.json" && pass "loyaltyml ablation"

lml calibrate-judge > "$tmp/calibration.json"
grep -q '"would_send"' "$tmp/calibration.json" && pass "loyaltyml calibrate-judge"

lml draft --brand harbor-slice --offer HS-BOGO --audience "app users who order ahead" > "$tmp/draft.json"
grep -q '"draft_id"' "$tmp/draft.json" && pass "loyaltyml draft"

lml golden-gate --candidate copy-v3 --incumbent copy-v2 > "$tmp/gate_pass.json"
grep -q '"passed": true' "$tmp/gate_pass.json" && pass "golden gate passes copy-v3"

if lml golden-gate --candidate copy-v3-terse --incumbent copy-v2 > "$tmp/gate_fail.json"; then
  echo "FAIL copy-v3-terse should not pass the gate"; exit 1
fi
grep -q '"hard_checks_all_pass"' "$tmp/gate_fail.json" && pass "golden gate blocks copy-v3-terse"

lml run-week > "$tmp/week.json"
grep -q '"decide"' "$tmp/week.json" && pass "loyaltyml run-week ran the next week"

echo "smoke passed"
