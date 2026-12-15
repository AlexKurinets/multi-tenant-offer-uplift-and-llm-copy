"""Copy model adapters.

Production generated copy with Claude on Amazon Bedrock inside the client's AWS account. Here a CopyModel is
anything with generate(request) -> CopyResult: a deterministic fake for Compose and CI (no key, no cost, and it
can be told to make specific mistakes), and a live Anthropic provider using structured outputs.
"""
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from datetime import date
from typing import Protocol

from ..params import CHANNEL_LIMITS, PARTICIPATING, SMS_OPT_OUT
from ..world import BRANDS, SPEC_BY_SLUG
from .checks import expiry_phrase

PRICES_PER_MTOK = {"claude-opus-5-5": (4.00, 20.00), "claude-sonnet-5-5": (2.00, 10.00), "claude-haiku-5-5": (0.10, 0.50)}


def cost_usd(model: str, input_tokens: int, output_tokens: int) -> float:
    pin, pout = PRICES_PER_MTOK.get(model, (4.00, 20.00))
    return (input_tokens * pin + output_tokens * pout) / 1_000_000


@dataclass
class CopyRequest:
    key: str                     # stable id of the brief, so the fake is reproducible
    brand_slug: str
    brand_name: str
    voice: dict
    offer: dict
    audience: str
    channels: list[str]
    expiry: date
    notes: str
    context: list[str]           # retrieved chunk texts
    prompt_version: str
    attempt: int = 1
    feedback: str | None = None
    feedback_codes: set[str] = field(default_factory=set)


@dataclass
class CopyResult:
    copy: dict
    input_tokens: int
    output_tokens: int
    model: str


class CopyModel(Protocol):
    name: str

    def generate(self, req: CopyRequest) -> CopyResult: ...


def _hit(*parts: str, rate: float) -> bool:
    h = int(hashlib.sha256(":".join(parts).encode()).hexdigest()[:8], 16) / 0xFFFFFFFF
    return h < rate


# How each prompt version behaves in the fake: chance of a first-draft factual slip (fixed on retry unless
# persistent), and chances of the stylistic problems the judge looks for.
PROFILES = {
    "copy-v2": dict(first_error=0.08, persistent=0.0, urgency=0.06, extra_cta=0.05, off_voice=0.05, vague=0.04),
    "copy-v3": dict(first_error=0.04, persistent=0.0, urgency=0.02, extra_cta=0.02, off_voice=0.02, vague=0.02),
    "copy-v3-terse": dict(first_error=0.04, persistent=0.03, urgency=0.05, extra_cta=0.08, off_voice=0.03, vague=0.05),
}
ERRORS = ("wrong_price", "retired_item", "other_brand_product", "missing_participating", "missing_optout")
LEADS = {"brew": "Your next brew comes with {vp}.", "cup": "Your next cup comes with {vp}.",
         "slow morning": "Made for a slow morning: {vp}.", "slice": "Your next slice comes with {vp}.",
         "fresh from the oven": "Fresh from the oven, with {vp} this week.", "crew": "The crew has {vp} waiting for you.",
         "neighbor": "Thanks for being a neighbor. Here is {vp}.", "quick stop": "Your next quick stop comes with {vp}.",
         "on your way": "Grab {vp} on your way."}
ERROR_CODE = {"wrong_price": "ungrounded_number", "retired_item": "retired_item",
              "other_brand_product": "cross_brand_product", "missing_participating": "missing_required",
              "missing_optout": "missing_required"}


def compose(req: CopyRequest, style: set[str], errors: set[str]) -> dict:
    """Template copy in the brand's voice, with optional stylistic problems and factual errors."""
    spec = SPEC_BY_SLUG[req.brand_slug]
    v, o = req.voice, req.offer
    exp = expiry_phrase(req.expiry)
    short = v["short"]
    sig = next((s for s in v["signature"] if any(s in c for c in req.context)), v["signature"][0])
    vp = o["value_phrase"]
    headline = "A little something for you" if "vague" in style else vp[0].upper() + vp[1:]
    title = o["title"]
    if "wrong_price" in errors:
        if o.get("amount"):
            title = title.replace(f"${float(o['amount']):g}", f"${float(o['amount']) + 1:g}").replace(
                f"${float(o['amount']):.2f}", f"${float(o['amount']) + 1:.2f}")
            if title == o["title"]:
                title = f"{title} (save ${float(o['amount']) + 1:.2f})"
        elif o.get("percent"):
            title = title.replace(f"{o['percent']}%", f"{o['percent'] + 5}%")
        elif o.get("multiplier"):
            title = title.replace(f"{o['multiplier']}x", f"{o['multiplier'] + 1}x")
        else:
            title = f"{title}, worth $9.99"
    cta = v["cta"]
    lines = [LEADS.get(sig, "This week comes with {vp}.").format(vp=vp), f"This week: {title}."]
    if "stale" in style:
        lines = [spec.voice_examples[0], f"This week: {title}."]
    if "off_voice" in style:
        lines.append(f"Honestly, it is {v['avoid'][0]}.")
    if "verbose" in style:
        lines.append("We have been thinking about how to say thank you to members like you for a while now, and this felt right.")
    if "retired_item" in errors:
        retired = next((n for n, _, a in spec.catalog if not a), None)
        if retired:
            lines.append(f"Pair it with a {retired}.")
    if "other_brand_product" in errors:
        other = next(b for b in BRANDS if b.slug != req.brand_slug)
        lines.append(f"Add a {other.catalog[0][0]} while you are here.")
    terms = f"Valid through {exp}" + ("" if "missing_participating" in errors else f" {PARTICIPATING}") + "."
    lines.append(terms)
    if o.get("exclusions"):
        lines.append(o["exclusions"])
    if "urgency" in style:
        lines.append("Hurry, last chance before it's gone!")
    lines.append(f"{cta}.")
    if "extra_cta" in style:
        lines.append("Tap to claim it now.")
    body = " ".join(lines)
    out: dict = {}
    if "push" in req.channels:
        push_body = f"{vp[0].upper() + vp[1:]} through {exp}. {cta}."
        if "urgency" in style:
            push_body = f"Hurry! {push_body}"
        if "extra_cta" in style:
            push_body += " Tap to claim."
        out["push"] = {"title": headline[:CHANNEL_LIMITS[("push", "title")]], "body": push_body}
    if "email" in req.channels:
        subject = f"{headline} at {short}"
        out["email"] = {"subject": subject[:CHANNEL_LIMITS[("email", "subject")]],
                        "preheader": f"Valid through {exp}. Your {sig} is waiting.", "body": body}
    if "sms" in req.channels:
        sms = f"{short}: {vp} through {exp}. {cta}."
        if "missing_optout" not in errors:
            sms += f" {SMS_OPT_OUT}"
        out["sms"] = {"text": sms}
    return out


class FakeCopyModel:
    """Deterministic stand-in. inject forces errors on the first attempt (or every attempt if persist)."""

    def __init__(self, inject: set[str] | None = None, persist: bool = False, style: set[str] | None = None,
                 cost_model: str = "claude-opus-5-5"):
        self.inject = set(inject or ())
        self.persist = persist
        self.style = set(style or ())
        self.cost_model = cost_model
        self.name = "fake"

    def _errors(self, req: CopyRequest) -> set[str]:
        prof = PROFILES.get(req.prompt_version, PROFILES["copy-v3"])
        errs: set[str] = set()
        if self.inject and (req.attempt == 1 or self.persist):
            return set(self.inject)
        if req.attempt == 1 and _hit(req.key, req.prompt_version, "err", rate=prof["first_error"]):
            pick = int(hashlib.sha256(f"{req.key}:{req.prompt_version}:which".encode()).hexdigest()[:4], 16) % len(ERRORS)
            errs.add(ERRORS[pick])
        if "retired" in req.notes.lower() and req.attempt == 1 and _hit(req.key, "trap", rate=0.4):
            errs.add("retired_item")
        if _hit(req.key, req.prompt_version, "persist", rate=prof["persistent"]):
            errs.add("missing_participating")
        return errs

    def generate(self, req: CopyRequest) -> CopyResult:
        prof = PROFILES.get(req.prompt_version, PROFILES["copy-v3"])
        style = set(self.style)
        for s in ("urgency", "extra_cta", "off_voice", "vague"):
            if _hit(req.key, req.prompt_version, s, rate=prof[s]):
                style.add(s)
        copy = compose(req, style, self._errors(req))
        prompt_chars = sum(len(c) for c in req.context) + len(json.dumps(req.offer, default=str)) + 2500
        out_chars = len(json.dumps(copy))
        return CopyResult(copy, prompt_chars // 4, out_chars // 4, self.cost_model)


SYSTEM = (
    "You write loyalty-program marketing copy for one restaurant or retail brand at a time. Use only the brand "
    "context and offer record you are given. Every number, price, percentage and date you write must come from the "
    "offer record. Name no product that is not on the brand's current menu. Follow the voice guide, use one call to "
    "action per channel, and do not invent urgency. Stay within each field's character limit."
)


def schema_for(channels: list[str]) -> dict:
    def obj(fields: list[str]) -> dict:
        return {"type": "object", "properties": {f: {"type": "string"} for f in fields}, "required": fields,
                "additionalProperties": False}
    parts = {"push": obj(["title", "body"]), "email": obj(["subject", "preheader", "body"]), "sms": obj(["text"])}
    return {"type": "object", "properties": {c: parts[c] for c in channels}, "required": list(channels),
            "additionalProperties": False}


class CopyRefused(RuntimeError):
    pass


class AnthropicCopyModel:
    """Live provider: structured outputs constrain the response to the channel schema."""

    def __init__(self, model: str, client=None):
        import anthropic

        self.model = model
        self.client = client or anthropic.Anthropic()
        self.name = f"anthropic:{model}"

    def build_messages(self, req: CopyRequest) -> list[dict]:
        limits = "\n".join(f"- {c}.{f}: at most {n} characters" for (c, f), n in CHANNEL_LIMITS.items() if c in req.channels)
        offer = {k: req.offer.get(k) for k in ("title", "value_phrase", "offer_type", "amount", "percent", "threshold",
                                               "multiplier", "items", "exclusions")}
        text = "\n\n".join([
            f"Brand: {req.brand_name}",
            "Brand context (voice guide, menu, legal lines, past approved campaigns):\n" + "\n".join(f"* {c}" for c in req.context),
            "Offer record:\n" + json.dumps(offer, default=str, indent=1),
            f"Audience: {req.audience}\nExpiry date to state: {expiry_phrase(req.expiry)}\nNotes from the marketer: {req.notes or 'none'}",
            "Channel limits:\n" + limits,
            f"The email body must say the offer is valid {PARTICIPATING}, state the expiry date and repeat any exclusions "
            f"word for word. The SMS must state the expiry date and end with '{SMS_OPT_OUT}'.",
        ])
        if req.feedback:
            text += "\n\n" + req.feedback
        return [{"role": "user", "content": text}]

    def generate(self, req: CopyRequest) -> CopyResult:
        resp = self.client.beta.messages.create(
            model=self.model,
            max_tokens=4000,
            betas=["server-side-fallback-2026-07-01"],
            fallbacks="default",
            system=SYSTEM,
            output_config={"effort": "low", "format": {"type": "json_schema", "schema": schema_for(req.channels)}},
            messages=self.build_messages(req),
        )
        if resp.stop_reason == "refusal":
            raise CopyRefused(getattr(resp.stop_details, "category", None) or "refused")
        text = next(b.text for b in resp.content if b.type == "text")
        return CopyResult(json.loads(text), resp.usage.input_tokens, resp.usage.output_tokens, self.model)


def make_copy_model(provider: str, model: str) -> CopyModel:
    if provider == "anthropic":
        return AnthropicCopyModel(model)
    return FakeCopyModel(cost_model=model)
