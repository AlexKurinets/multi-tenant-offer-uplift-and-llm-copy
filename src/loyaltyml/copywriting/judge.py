"""Layer 2: the LLM judge, scored one criterion at a time, pass or fail with a quoted reason.

Four criteria can be automated once the judge agrees with marketers (Cohen's kappa >= 0.6): on_voice,
offer_clarity, one_cta, no_pressure. "would_send" is scored too, so its agreement is measured, but it stays
with people unless it clears the same bar. Rubric v1 asked for on-voice as one overall question; v2 splits it into
concrete sub-checks. The fake judge reproduces both, including v1's habit of rewarding longer copy.
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Protocol

from ..world import CTA_LEXICON, URGENCY

CRITERIA = ("on_voice", "offer_clarity", "one_cta", "no_pressure")
HUMAN_ONLY = ("would_send",)
ALL_CRITERIA = CRITERIA + HUMAN_ONLY


@dataclass
class Verdict:
    passed: bool
    reason: str


class Judge(Protocol):
    name: str

    def score(self, copy: dict, offer: dict, voice: dict, criterion: str, rubric: str = "v2") -> Verdict: ...

    def compare(self, first: dict, second: dict, offer: dict, voice: dict) -> str: ...


def _texts(copy: dict) -> list[tuple[str, str]]:
    out = []
    for ch, part in copy.items():
        if part:
            for f, v in part.items():
                out.append((f"{ch}.{f}", v))
    return out


def _main_texts(copy: dict) -> list[tuple[str, str]]:
    main = {"push": "body", "email": "body", "sms": "text"}
    return [(f"{ch}.{main[ch]}", part[main[ch]]) for ch, part in copy.items() if part]


class FakeJudge:
    name = "fake-judge"

    def score(self, copy: dict, offer: dict, voice: dict, criterion: str, rubric: str = "v2") -> Verdict:
        texts = _texts(copy)
        joined = " ".join(t for _, t in texts).lower()
        if criterion == "on_voice":
            if rubric == "v1":
                body = (copy.get("email") or {}).get("body", "")
                if len(body) >= 260 and not any(w in joined for w in voice["avoid"]):
                    return Verdict(True, "reads warm and complete")
                return Verdict(False, "feels thin for this brand")
            bad = next((w for w in voice["avoid"] if w in joined), None)
            if bad:
                return Verdict(False, f"uses '{bad}', which the voice guide avoids")
            if not any(s in joined for s in voice["signature"]):
                return Verdict(False, "none of the brand's own words appear")
            for where, t in texts:
                if t.count("!") > voice["max_exclaims"]:
                    return Verdict(False, f"{where} has {t.count('!')} exclamation marks")
            return Verdict(True, "uses the brand's words and none it avoids")
        if criterion == "offer_clarity":
            vp = offer["value_phrase"].lower()
            heads = [(copy.get("push") or {}).get("title", ""), (copy.get("email") or {}).get("subject", "")]
            if any(vp[:18] in h.lower() for h in heads if h):
                return Verdict(True, f"states '{offer['value_phrase']}' up front")
            return Verdict(False, f"the headline never says what the offer is: '{heads[0] or heads[1]}'")
        if criterion == "one_cta":
            ctas = set(CTA_LEXICON) | {voice["cta"].lower()}
            for where, t in _main_texts(copy):
                low = t.lower()
                found = [c for c in ctas if c in low]
                # "order now" is contained in "order now for pickup"; count the longest matches only
                found = [c for c in found if not any(c != d and c in d for d in found)]
                if len(found) != 1:
                    return Verdict(False, f"{where} has {len(found)} calls to action: {found}")
            return Verdict(True, "one call to action per channel")
        if criterion == "no_pressure":
            hit = next((u for u in URGENCY if u in joined), None)
            if hit:
                return Verdict(False, f"says '{hit}', urgency the offer does not have")
            return Verdict(True, "no invented urgency")
        if criterion == "would_send":
            ok = all(self.score(copy, offer, voice, c, rubric).passed for c in CRITERIA)
            return Verdict(ok, "nothing I would change" if ok else "I would edit this before sending")
        raise ValueError(criterion)

    def compare(self, first: dict, second: dict, offer: dict, voice: dict) -> str:
        """Overall preference. Like the production judge before the fix, it leans toward whatever it read first
        when the two are close."""
        def s(c: dict) -> int:
            return sum(self.score(c, offer, voice, k).passed for k in CRITERIA)
        a, b = s(first), s(second)
        if abs(a - b) <= 1:
            return "first"
        return "first" if a > b else "second"


def pairwise(judge: Judge, a: dict, b: dict, offer: dict, voice: dict) -> str:
    """Run the comparison in both orders and count only a consistent win; anything else is a tie."""
    ab = judge.compare(a, b, offer, voice)
    ba = judge.compare(b, a, offer, voice)
    if ab == "first" and ba == "second":
        return "a"
    if ab == "second" and ba == "first":
        return "b"
    return "tie"


RUBRIC = {
    "on_voice": "Does the copy sound like this brand? Check each: (a) it uses at least one of the brand's own words; "
                "(b) it uses none of the words the voice guide avoids; (c) no field has more exclamation marks than the "
                "guide allows. Fail if any check fails.",
    "offer_clarity": "Does the push title or the email subject state what the offer is, in the offer's own terms?",
    "one_cta": "Does each channel's main text carry exactly one call to action?",
    "no_pressure": "Is the copy free of urgency the offer does not have (last chance, hurry, countdowns)?",
    "would_send": "Would the brand's marketer send this as is?",
}
VERDICT_SCHEMA = {"type": "object", "properties": {"passed": {"type": "boolean"}, "quote": {"type": "string"},
                                                    "reason": {"type": "string"}},
                  "required": ["passed", "quote", "reason"], "additionalProperties": False}


class AnthropicJudge:
    """One request per criterion, so a long overall answer cannot blur the criteria together."""

    def __init__(self, model: str, client=None):
        import anthropic

        self.model = model
        self.client = client or anthropic.Anthropic()
        self.name = f"anthropic:{model}"

    def score(self, copy: dict, offer: dict, voice: dict, criterion: str, rubric: str = "v2") -> Verdict:
        prompt = "\n\n".join([
            f"Criterion: {RUBRIC[criterion]}",
            "Voice guide: " + json.dumps(voice),
            "Offer: " + json.dumps({k: offer.get(k) for k in ("title", "value_phrase", "exclusions")}, default=str),
            "Copy:\n" + json.dumps(copy, indent=1),
            "Answer pass or fail for this criterion only, quote the words that decided it, and give one sentence of reason.",
        ])
        resp = self.client.beta.messages.create(
            model=self.model, max_tokens=2000, betas=["server-side-fallback-2026-07-01"], fallbacks="default",
            output_config={"effort": "low", "format": {"type": "json_schema", "schema": VERDICT_SCHEMA}},
            messages=[{"role": "user", "content": prompt}])
        if resp.stop_reason == "refusal":
            return Verdict(False, "judge declined; route to a person")
        data = json.loads(next(b.text for b in resp.content if b.type == "text"))
        return Verdict(bool(data["passed"]), f"\"{data['quote']}\": {data['reason']}")

    def compare(self, first: dict, second: dict, offer: dict, voice: dict) -> str:
        s = [sum(self.score(c, offer, voice, k).passed for k in CRITERIA) for c in (first, second)]
        return "first" if s[0] >= s[1] else "second"


def make_judge(provider: str, model: str) -> Judge:
    if provider == "anthropic":
        return AnthropicJudge(model)
    return FakeJudge()

