"""Design parameters. Every number the decisioning and evaluation code depends on lives here."""
from __future__ import annotations

from datetime import date, timedelta

# Holdouts: persistent, member-level, by a salted hash per brand, reassigned once a year.
RULES_ARM_SHARE = 0.05       # business-as-usual RFM offers
NO_OFFER_ARM_SHARE = 0.02    # no offers at all
EXPLORATION_SHARE = 0.10     # share of ML-arm decisions drawn uniformly from the eligible offers

# Outcome: gross margin net of discounts over the 28 days after a decision.
OUTCOME_WEEKS = 4

# Each brand's weekly discount budget per ML-arm member, set once at program start from its rules period.
BUDGET_SHARE_OF_RULES = 0.85

# Promotion gate: doubly robust off-policy estimate on the exploration logs.
GATE_CI = 0.90               # lower bound of this interval of (candidate - incumbent) must be above zero
GATE_EVAL_WEEKS = 3          # most recent matured exploration weeks held out for the gate
GATE_BOOTSTRAP = 1000

# Readout: CUPED with an 8-week pre-period, 95% bootstrap interval over members.
PRE_PERIOD_WEEKS = 8
READOUT_CI = 0.95
READOUT_BOOTSTRAP = 2000
READOUT_WEEKS = 12

# Copy assistant.
RRF_K = 60
RETRIEVAL_CANDIDATES = 20
RETRIEVAL_TOP_K = 6
MAX_ATTEMPTS = 2             # first draft plus one retry with the failure message
KAPPA_THRESHOLD = 0.6        # a judge criterion is automated only at or above this agreement
CALIBRATION_SET_SIZE = 600
GOLDEN_SET_SIZE = 400
JUDGE_NONINFERIORITY_POINTS = 2.0
JUDGE_GATE_CI = 0.90
P95_LATENCY_BUDGET_S = 8.0

CHANNEL_LIMITS = {
    ("push", "title"): 40,
    ("push", "body"): 110,
    ("email", "subject"): 60,
    ("email", "preheader"): 90,
    ("email", "body"): 600,
    ("sms", "text"): 160,
}
SMS_OPT_OUT = "Reply STOP to opt out"
PARTICIPATING = "at participating locations"

# Calendar for the synthetic replay: week 0 is the first week a candidate model can be gated against the rules.
WEEK0 = date(2026, 6, 1)
FIRST_WEEK = -38             # start of the replay (12 weeks of warm-up history before the rules period)
RULES_START = -26            # rules-only period whose redemptions train the naive ablation model
PROGRAM_START = -16          # holdouts assigned and exploration switched on (ten weeks of data before the first gate)
READOUT_START = 0            # first weekly gate; a brand goes live at its first promotion
LAST_WEEK = READOUT_START + READOUT_WEEKS - 1   # the replay runs at least this far
MAX_WEEK = 23                # and stops once every brand has 12 weeks live, or here


def week_date(week: int) -> date:
    return WEEK0 + timedelta(days=7 * week)


def holdout_label(week: int) -> str:
    """Holdouts are reassigned once a year: the hash label is the calendar year of the week."""
    return f"holdout-{week_date(week).year}"
