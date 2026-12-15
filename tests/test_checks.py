"""Layer 1 deterministic checks, on drafts from the template composer with one fault at a time."""
import copy as copylib
from dataclasses import asdict
from datetime import date

import pytest

from loyaltyml.copywriting.checks import ground_numbers, run_checks
from loyaltyml.copywriting.providers import CopyRequest, compose
from loyaltyml.world import BRANDS, BRINDLEWOOD, HARBOR_SLICE, QUILLFEATHER

EXPIRY = date(2026, 6, 7)
CATALOG = {(b.slug, n): a for b in BRANDS for n, _, a in b.catalog}


def offer_row(spec, code):
    o = next(x for x in spec.offers if x.code == code)
    d = asdict(o)
    d["items"] = list(o.items)
    return d


def voice(spec):
    return {"short": spec.short, "tone": spec.tone, "signature": list(spec.signature), "cta": spec.cta,
            "avoid": list(spec.avoid), "banned": list(spec.banned), "max_exclaims": spec.max_exclaims}


def mentions_for(spec):
    def mentions(text):
        low = text.lower()
        return [{"name": n, "own_brand": s == spec.slug, "active": a} for (s, n), a in CATALOG.items() if n.lower() in low]
    return mentions


def draft(spec, code, errors=(), style=(), channels=("push", "email", "sms")):
    req = CopyRequest(key="t", brand_slug=spec.slug, brand_name=spec.name, voice=voice(spec), offer=offer_row(spec, code),
                      audience="all", channels=list(channels), expiry=EXPIRY, notes="", context=[], prompt_version="copy-v3")
    return compose(req, set(style), set(errors))


def check(spec, code, raw, channels=("push", "email", "sms")):
    prices = {n: p for n, p, a in spec.catalog if a}
    return run_checks(raw, offer_row(spec, code), voice(spec), EXPIRY, list(channels), mentions_for(spec), prices)


@pytest.mark.parametrize("spec", BRANDS, ids=lambda s: s.slug)
def test_clean_drafts_pass_for_every_offer(spec):
    for o in spec.offers:
        fails = check(spec, o.code, draft(spec, o.code))
        assert fails == [], (o.code, fails)


@pytest.mark.parametrize("error,code", [
    ("wrong_price", "ungrounded_number"), ("retired_item", "retired_item"),
    ("other_brand_product", "cross_brand_product"), ("missing_participating", "missing_required"),
    ("missing_optout", "missing_required"),
])
def test_each_injected_error_is_caught(error, code):
    fails = check(BRINDLEWOOD, "BW-DRINK1", draft(BRINDLEWOOD, "BW-DRINK1", errors=[error]))
    assert code in {f.code for f in fails}


def test_wrong_percent_and_wrong_multiplier_are_caught():
    raw = draft(BRINDLEWOOD, "BW-20PCT")
    raw["email"]["body"] = raw["email"]["body"].replace("20%", "25%")
    assert any(f.code == "ungrounded_number" and "25%" in f.detail for f in check(BRINDLEWOOD, "BW-20PCT", raw))
    raw = draft(HARBOR_SLICE, "HS-2XPTS")
    raw["push"]["title"] = "3x points this week"
    assert any("3x" in f.detail for f in check(HARBOR_SLICE, "HS-2XPTS", raw))


def test_dates_must_be_the_expiry():
    assert ground_numbers("Valid through June 7.", {"items": []}, {}, EXPIRY) == []
    assert ground_numbers("Valid through Jun 7 or 6/7.", {"items": []}, {}, EXPIRY) == []
    assert ground_numbers("Valid through June 9.", {"items": []}, {}, EXPIRY) == ["June 9"]
    assert ground_numbers("Back on 7/4.", {"items": []}, {}, EXPIRY) == ["7/4"]


def test_threshold_and_item_prices_are_grounded():
    o = offer_row(HARBOR_SLICE, "HS-5OFF25")
    assert ground_numbers("$5 off orders of $25 or more", o, {}, EXPIRY) == []
    assert ground_numbers("$5 off orders of $30 or more", o, {}, EXPIRY) == ["$30"]
    o = offer_row(QUILLFEATHER, "QF-FOUNTAIN")
    assert ground_numbers("a $1.99 Fountain Drink on us", o, {"Fountain Drink": 1.99}, EXPIRY) == []
    assert ground_numbers("save 3 dollars", o, {}, EXPIRY) == ["3"]


def test_exclusions_must_be_repeated_word_for_word():
    raw = draft(QUILLFEATHER, "QF-2OFF15")
    raw["email"]["body"] = raw["email"]["body"].replace("Excludes fuel, tobacco, alcohol, lottery and gift cards.", "Some exclusions apply.")
    assert any(f.code == "missing_required" and "exclusions" in f.detail for f in check(QUILLFEATHER, "QF-2OFF15", raw))


def test_banned_phrases_and_free_claims():
    raw = draft(HARBOR_SLICE, "HS-5OFF25")
    raw["push"]["body"] = "The cheapest pizza around. Order now for pickup."
    raw["sms"]["text"] = raw["sms"]["text"].replace("Harbor Slice:", "Harbor Slice: free delivery and")
    codes = [f.detail for f in check(HARBOR_SLICE, "HS-5OFF25", raw) if f.code == "banned_phrase"]
    assert any("cheapest pizza" in d for d in codes) and any("'free'" in d for d in codes)
    # "free" is fine when the offer really gives an item away
    assert check(HARBOR_SLICE, "HS-KNOTS", draft(HARBOR_SLICE, "HS-KNOTS")) == []


def test_lengths_and_missing_channels():
    raw = draft(BRINDLEWOOD, "BW-DRINK1")
    raw["push"]["title"] = "x" * 41
    raw2 = copylib.deepcopy(raw)
    del raw2["sms"]
    assert any(f.code == "length" and f.field == "title" for f in check(BRINDLEWOOD, "BW-DRINK1", raw))
    assert any(f.code == "schema" and f.channel == "sms" for f in check(BRINDLEWOOD, "BW-DRINK1", raw2))


def test_malformed_payload_is_a_schema_failure():
    fails = check(BRINDLEWOOD, "BW-DRINK1", {"push": {"title": "only a title"}})
    assert fails and fails[0].code == "schema"
