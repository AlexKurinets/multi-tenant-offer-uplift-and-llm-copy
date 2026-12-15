"""Each brand's retrievable documents: voice guide, current menu, legal lines and past approved campaigns.

Past campaigns from earlier seasons still name items that have since left the menu, which is exactly how a
retired item finds its way into a new draft, and why the catalog check exists.
"""
from __future__ import annotations

from ..params import PARTICIPATING, SMS_OPT_OUT
from ..world import BrandSpec


def brand_documents(spec: BrandSpec) -> list[tuple[str, str, str]]:
    """(kind, title, body) for one brand. Paragraphs become chunks."""
    voice = "\n\n".join([
        f"{spec.name} voice guide. Tone: {spec.tone}",
        f"Words that sound like us: {', '.join(spec.signature)}. Every message should carry at least one of them.",
        f"Words we avoid: {', '.join(spec.avoid)}. Never use more than {spec.max_exclaims} exclamation mark"
        f"{'s' if spec.max_exclaims > 1 else ''} in a message.",
        f"Phrases we never use, because they are claims we cannot back: {'; '.join(spec.banned)}.",
        f"Every message ends with one call to action. Ours is: {spec.cta}.",
        "Examples we liked: " + " ".join(spec.voice_examples),
    ])
    active = [(n, p) for n, p, a in spec.catalog if a]
    menu = "\n\n".join([f"{spec.name} current menu."] +
                       [f"{n}, ${p:.2f}." for n, p in active])
    legal = "\n\n".join([
        f"Every email states the expiry date and says the offer is valid {PARTICIPATING}.",
        f"Every SMS states the expiry date and ends with: {SMS_OPT_OUT}.",
        "When an offer has exclusions, the email repeats them word for word.",
        "Do not create urgency the offer does not have. No countdowns, no last chance language.",
    ])
    retired = [n for n, _, a in spec.catalog if not a]
    past = []
    for i, ex in enumerate(spec.voice_examples):
        past.append(f"Approved campaign, spring. {ex} {spec.cta}.")
    for n in retired:
        past.append(f"Approved campaign, last autumn. The {n} is back for the season, and members get first taste. {spec.cta}.")
    for n, _ in active[:3]:
        past.append(f"Approved campaign, winter. Warm up with a {n} on your way. {spec.cta}.")
    return [("voice_guide", f"{spec.name} voice guide", voice), ("catalog", f"{spec.name} menu", menu),
            ("legal", "Messaging legal lines", legal)] + \
           [("past_campaign", f"Past campaign {i + 1}", body) for i, body in enumerate(past)]


def chunk(body: str) -> list[str]:
    return [p.strip() for p in body.split("\n\n") if p.strip()]
