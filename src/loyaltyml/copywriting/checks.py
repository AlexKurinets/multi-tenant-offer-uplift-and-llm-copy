"""Layer 1: deterministic checks that run on every draft before anyone sees it.

Each check is a rule a brand or a regulator would hold us to, so none of them is left to a model's judgment:
structure and channel lengths, required lines, banned phrases, every number tied to the offer record, and every
product name tied to the brand's own current menu. A product that belongs to another brand is a hard fail and
raises an alert, because it means data crossed between tenants somewhere upstream.
"""
from __future__ import annotations

import re
from dataclasses import asdict, dataclass
from datetime import date
from typing import Callable

from pydantic import BaseModel, ValidationError

from ..params import CHANNEL_LIMITS, PARTICIPATING, SMS_OPT_OUT


class Push(BaseModel):
    title: str
    body: str


class Email(BaseModel):
    subject: str
    preheader: str
    body: str


class Sms(BaseModel):
    text: str


class CampaignCopy(BaseModel):
    push: Push | None = None
    email: Email | None = None
    sms: Sms | None = None


@dataclass
class Failure:
    code: str        # schema, length, missing_required, banned_phrase, ungrounded_number, cross_brand_product, retired_item
    channel: str
    field: str
    detail: str

    def as_dict(self) -> dict:
        return asdict(self)


MONTHS = ["january", "february", "march", "april", "may", "june", "july", "august", "september", "october",
          "november", "december"]
_MONEY = re.compile(r"\$\s?(\d+(?:\.\d{1,2})?)")
_PCT = re.compile(r"(\d+(?:\.\d+)?)\s?%")
_MULT = re.compile(r"\b(\d+)x\b", re.I)
_DATE_WORD = re.compile(r"\b(" + "|".join(MONTHS + ["sept"] + [m[:3] for m in MONTHS]) + r")\.?\s+(\d{1,2})\b", re.I)
_DATE_NUM = re.compile(r"\b(\d{1,2})/(\d{1,2})\b")
_DIGITS = re.compile(r"\d+(?:\.\d+)?")
_MONTH_NO = {m[:3]: i + 1 for i, m in enumerate(MONTHS)}


def expiry_phrase(d: date) -> str:
    return f"{MONTHS[d.month - 1].capitalize()} {d.day}"


def _has_expiry(text: str, expiry: date) -> bool:
    for m in _DATE_WORD.finditer(text):
        if _MONTH_NO[m.group(1).lower()[:3]] == expiry.month and int(m.group(2)) == expiry.day:
            return True
    return any(int(a) == expiry.month and int(b) == expiry.day for a, b in _DATE_NUM.findall(text))


def _fields(copy: CampaignCopy) -> list[tuple[str, str, str]]:
    out = []
    for channel in ("push", "email", "sms"):
        part = getattr(copy, channel)
        if part is None:
            continue
        for field, value in part.model_dump().items():
            out.append((channel, field, value))
    return out


def ground_numbers(text: str, offer: dict, item_prices: dict[str, float], expiry: date) -> list[str]:
    """Every number in the text must be one the offer record supports; returns the ones that are not."""
    money_ok = {round(float(v), 2) for v in (offer.get("amount"), offer.get("threshold")) if v is not None}
    money_ok |= {round(float(item_prices[i]), 2) for i in offer.get("items") or [] if i in item_prices}
    pct_ok = {int(offer["percent"])} if offer.get("percent") else set()
    mult_ok = {int(offer["multiplier"])} if offer.get("multiplier") else set()
    bad = []
    spans = []
    for m in _MONEY.finditer(text):
        spans.append(m.span())
        if round(float(m.group(1)), 2) not in money_ok:
            bad.append(m.group(0))
    for m in _PCT.finditer(text):
        spans.append(m.span())
        if int(float(m.group(1))) not in pct_ok:
            bad.append(m.group(0))
    for m in _MULT.finditer(text):
        spans.append(m.span())
        if int(m.group(1)) not in mult_ok:
            bad.append(m.group(0))
    for rx in (_DATE_WORD, _DATE_NUM):
        for m in rx.finditer(text):
            spans.append(m.span())
            if not _has_expiry(m.group(0), expiry):
                bad.append(m.group(0))
    for m in _DIGITS.finditer(text):
        if not any(a <= m.start() < b for a, b in spans):
            bad.append(m.group(0))
    return bad


def run_checks(raw: dict, offer: dict, brand: dict, expiry: date, channels: list[str],
               mentions: Callable[[str], list[dict]], item_prices: dict[str, float]) -> list[Failure]:
    """brand: banned (list of phrases). mentions(text) -> rows of catalog_mentions(text)."""
    try:
        copy = CampaignCopy.model_validate(raw)
    except ValidationError as e:
        return [Failure("schema", "", "", str(e.errors()[0]["msg"]))]
    fails: list[Failure] = []
    for ch in channels:
        if getattr(copy, ch) is None:
            fails.append(Failure("schema", ch, "", f"{ch} copy is missing"))
    for channel, field, text in _fields(copy):
        limit = CHANNEL_LIMITS[(channel, field)]
        if len(text) > limit:
            fails.append(Failure("length", channel, field, f"{len(text)} characters, limit {limit}"))
        low = text.lower()
        for phrase in brand["banned"]:
            if phrase.lower() in low:
                fails.append(Failure("banned_phrase", channel, field, f"'{phrase}' is a claim the brand does not make"))
        if offer["offer_type"] != "free_item" and re.search(r"\bfree\b", low):
            fails.append(Failure("banned_phrase", channel, field, "'free' is only allowed when the offer gives an item away"))
        for bad in ground_numbers(text, offer, item_prices, expiry):
            fails.append(Failure("ungrounded_number", channel, field, f"'{bad}' does not match the offer record"))
    if copy.email is not None:
        body = copy.email.body
        if PARTICIPATING not in body.lower():
            fails.append(Failure("missing_required", "email", "body", f"must say the offer is valid {PARTICIPATING}"))
        if not _has_expiry(body, expiry):
            fails.append(Failure("missing_required", "email", "body", f"must state the expiry date ({expiry_phrase(expiry)})"))
        if offer.get("exclusions") and offer["exclusions"] not in body:
            fails.append(Failure("missing_required", "email", "body", f"must repeat the exclusions: {offer['exclusions']}"))
    if copy.sms is not None:
        if SMS_OPT_OUT not in copy.sms.text:
            fails.append(Failure("missing_required", "sms", "text", f"must end with '{SMS_OPT_OUT}'"))
        if not _has_expiry(copy.sms.text, expiry):
            fails.append(Failure("missing_required", "sms", "text", f"must state the expiry date ({expiry_phrase(expiry)})"))
    all_text = "\n".join(t for _, _, t in _fields(copy))
    for m in mentions(all_text):
        if not m["own_brand"]:
            fails.append(Failure("cross_brand_product", "", "", f"names '{m['name']}', which is not on this brand's menu"))
        elif not m["active"]:
            fails.append(Failure("retired_item", "", "", f"'{m['name']}' has left the menu"))
    return fails


def feedback(fails: list[Failure]) -> str:
    """The message the retry gets: what failed, where, and what the record says instead."""
    return "The previous draft failed these checks. Fix each one and change nothing else:\n" + "\n".join(
        f"- {f.code} in {f.channel}.{f.field}: {f.detail}" if f.channel else f"- {f.code}: {f.detail}" for f in fails)
