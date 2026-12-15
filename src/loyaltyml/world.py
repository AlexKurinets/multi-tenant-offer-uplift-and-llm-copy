"""The synthetic platform: three invented brands, their offers, catalogs, voice guides and member populations.

Every brand, product, figure and line of copy here is made up. The response parameters (lift, redeem_rate,
affinity) belong to the simulator's hidden ground truth; the decisioning code never reads them.
"""
from __future__ import annotations

from dataclasses import dataclass, field


@dataclass(frozen=True)
class OfferSpec:
    code: str
    title: str
    value_phrase: str          # the short phrase copy must use to state the offer
    offer_type: str
    face_value: float
    lift: float                # ground truth: visit-rate lift at sensitivity 1
    redeem_rate: float         # ground truth: chance of redeeming in a week with a visit
    amount: float | None = None
    percent: int | None = None
    threshold: float | None = None
    multiplier: int | None = None
    items: tuple[str, ...] = ()
    exclusions: str | None = None
    eligibility: dict = field(default_factory=dict)
    rules_role: str | None = None
    affinity: str = "none"     # ground truth: which member trait makes the offer work better


@dataclass(frozen=True)
class BrandSpec:
    slug: str
    name: str
    short: str
    vertical: str
    platform: str
    members_full: int
    members_small: int
    rate_median: float         # visits per week
    rate_sigma: float
    margin_median: float       # gross margin per visit, dollars
    margin_sigma: float
    catalog: tuple[tuple[str, float, bool], ...]
    offers: tuple[OfferSpec, ...]
    tone: str
    signature: tuple[str, ...]
    cta: str
    avoid: tuple[str, ...]
    banned: tuple[str, ...]
    max_exclaims: int
    voice_examples: tuple[str, ...]


URGENCY = ("hurry", "last chance", "don't miss out", "act now", "only today", "before it's gone", "running out")
CTA_LEXICON = ("order ahead in the app", "order now for pickup", "show your loyalty code at checkout",
               "tap to claim", "claim it now", "visit us today", "order now")

BRINDLEWOOD = BrandSpec(
    slug="brindlewood", name="Brindlewood Coffee", short="Brindlewood", vertical="coffee", platform="braze",
    members_full=40000, members_small=6000, rate_median=1.4, rate_sigma=0.7, margin_median=2.60, margin_sigma=0.25,
    catalog=(("Handcrafted Latte", 5.25, True), ("Drip Coffee", 2.75, True), ("Cold Brew", 4.50, True),
             ("Butter Croissant", 3.25, True), ("Blueberry Scone", 3.50, True), ("Breakfast Sandwich", 6.25, True),
             ("Pumpkin Loaf", 3.75, False), ("Maple Oat Latte", 5.75, False)),
    offers=(
        OfferSpec("BW-DRINK1", "$1 off any handcrafted drink", "$1 off any drink", "amount_off", 1.00, 0.54, 0.55,
                  amount=1.00, rules_role="default"),
        OfferSpec("BW-PASTRY", "A free Butter Croissant with any drink", "a free Butter Croissant", "free_item", 1.30,
                  0.63, 0.60, items=("Butter Croissant",), affinity="morning"),
        OfferSpec("BW-2XPTS", "2x points on every visit this week", "2x points this week", "points_multiplier", 0.35,
                  0.18, 0.90, multiplier=2, rules_role="loyal", affinity="app"),
        OfferSpec("BW-20PCT", "20% off your order", "20% off your order", "percent_off", 1.10, 0.63, 0.50, percent=20,
                  exclusions="Excludes whole-bean bags and gift cards.", rules_role="at_risk"),
        OfferSpec("BW-BOGO", "Buy one drink, get one 50% off", "buy one drink, get one 50% off", "bogo", 2.40, 0.72,
                  0.35, percent=50, eligibility={"app_only": True}, affinity="app"),
        OfferSpec("BW-WINBACK", "$3 off your next visit", "$3 off your next visit", "amount_off", 3.00, 1.62, 0.65,
                  amount=3.00, eligibility={"min_weeks_since_visit": 3}, rules_role="lapsed"),
        OfferSpec("BW-WELCOME", "A free Drip Coffee for new members", "a free Drip Coffee", "free_item", 0.60, 0.90,
                  0.70, items=("Drip Coffee",), eligibility={"max_tenure_weeks": 8}, rules_role="new"),
    ),
    tone="Warm and unhurried. Speak as we. One idea per sentence, no shouting.",
    signature=("brew", "cup", "slow morning"), cta="Order ahead in the app",
    avoid=("awesome", "crazy", "insane", "epic"), banned=("best coffee in town", "guaranteed", "healthiest"),
    max_exclaims=1,
    voice_examples=(
        "Your next cup is on the house. We saved you a seat by the window.",
        "A slow morning deserves a good brew. Come find yours this week.",
        "We roast in small batches so every cup tastes the way it should.",
    ),
)

HARBOR_SLICE = BrandSpec(
    slug="harbor-slice", name="Harbor Slice Pizza", short="Harbor Slice", vertical="pizza", platform="klaviyo",
    members_full=20000, members_small=3500, rate_median=0.45, rate_sigma=0.6, margin_median=9.50, margin_sigma=0.30,
    catalog=(("Large Pepperoni Pizza", 18.99, True), ("Large Cheese Pizza", 16.99, True), ("Garlic Knots", 5.49, True),
             ("Caesar Salad", 7.99, True), ("Buffalo Wings", 11.99, True), ("Cannoli", 4.49, True),
             ("Truffle Mushroom Pizza", 21.99, False)),
    offers=(
        OfferSpec("HS-5OFF25", "$5 off orders of $25 or more", "$5 off orders of $25+", "amount_off", 5.00, 0.54, 0.45,
                  amount=5.00, threshold=25.00, rules_role="default"),
        OfferSpec("HS-KNOTS", "Free Garlic Knots with any large pizza", "free Garlic Knots", "free_item", 1.60, 0.54,
                  0.55, items=("Garlic Knots",), affinity="app"),
        OfferSpec("HS-2XPTS", "2x points on every order this week", "2x points this week", "points_multiplier", 0.90,
                  0.14, 0.90, multiplier=2, rules_role="loyal", affinity="app"),
        OfferSpec("HS-15PICKUP", "15% off pickup orders", "15% off pickup", "percent_off", 2.70, 0.54, 0.50, percent=15,
                  exclusions="Excludes delivery fees and gift cards.", rules_role="at_risk"),
        OfferSpec("HS-BOGO", "Buy one large pizza, get one 50% off", "buy one large pizza, get one 50% off", "bogo",
                  8.50, 0.99, 0.30, percent=50),
        OfferSpec("HS-WINBACK", "$8 off your next order", "$8 off your next order", "amount_off", 8.00, 1.80, 0.60,
                  amount=8.00, eligibility={"min_weeks_since_visit": 4}, rules_role="lapsed"),
    ),
    tone="Playful and quick. Short sentences. A pizza pun is fine, two is too many.",
    signature=("slice", "fresh from the oven", "crew"), cta="Order now for pickup",
    avoid=("gourmet", "artisanal", "exquisite", "luxurious"), banned=("cheapest pizza", "guaranteed", "world famous"),
    max_exclaims=2,
    voice_examples=(
        "Hot, fresh from the oven, and a little cheaper this week.",
        "Pizza night is calling. The crew saved you a slice.",
        "Knots on us. You bring the appetite.",
    ),
)

QUILLFEATHER = BrandSpec(
    slug="quillfeather", name="Quillfeather Market", short="Quillfeather", vertical="convenience", platform="braze",
    members_full=10000, members_small=2000, rate_median=2.0, rate_sigma=0.6, margin_median=2.10, margin_sigma=0.30,
    catalog=(("Fountain Drink", 1.99, True), ("Deli Sandwich", 6.49, True), ("Hot Coffee", 1.79, True),
             ("Granola Bar", 1.49, True), ("Hot Dog", 2.49, True), ("Bottled Water", 1.29, True),
             ("Breakfast Burrito", 3.99, True), ("Sparkling Kombucha", 3.49, False)),
    offers=(
        OfferSpec("QF-COFFEE50", "$0.50 off any Hot Coffee", "$0.50 off Hot Coffee", "amount_off", 0.50, 0.27, 0.60,
                  amount=0.50, items=("Hot Coffee",), rules_role="default", affinity="morning"),
        OfferSpec("QF-FOUNTAIN", "A free Fountain Drink with any Deli Sandwich", "a free Fountain Drink", "free_item",
                  0.40, 0.45, 0.50, items=("Fountain Drink", "Deli Sandwich")),
        OfferSpec("QF-2XPTS", "2x points on every visit this week", "2x points this week", "points_multiplier", 0.25,
                  0.11, 0.90, multiplier=2, rules_role="loyal", affinity="app"),
        OfferSpec("QF-2OFF15", "$2 off purchases of $15 or more", "$2 off $15 or more", "amount_off", 2.00, 0.45, 0.30,
                  amount=2.00, threshold=15.00, exclusions="Excludes fuel, tobacco, alcohol, lottery and gift cards.",
                  rules_role="at_risk"),
        OfferSpec("QF-BOGOBAR", "Buy one Granola Bar, get one 50% off", "buy one Granola Bar, get one 50% off", "bogo",
                  0.75, 0.22, 0.40, percent=50, items=("Granola Bar",)),
        OfferSpec("QF-10PCT", "10% off your basket", "10% off your basket", "percent_off", 0.90, 0.36, 0.45, percent=10,
                  exclusions="Excludes fuel, tobacco, alcohol, lottery and gift cards."),
        OfferSpec("QF-WINBACK", "$3 off your next visit", "$3 off your next visit", "amount_off", 3.00, 1.44, 0.60,
                  amount=3.00, exclusions="Excludes fuel, tobacco, alcohol, lottery and gift cards.",
                  eligibility={"min_weeks_since_visit": 2}, rules_role="lapsed"),
        OfferSpec("QF-WELCOME", "A free Hot Dog for new members", "a free Hot Dog", "free_item", 0.90, 0.81, 0.65,
                  items=("Hot Dog",), eligibility={"max_tenure_weeks": 8}, rules_role="new"),
    ),
    tone="Practical and neighborly. Plain words, no hype.",
    signature=("neighbor", "quick stop", "on your way"), cta="Show your loyalty code at checkout",
    avoid=("luxury", "indulge", "decadent", "exclusive"), banned=("lowest prices", "guaranteed", "healthy"),
    max_exclaims=1,
    voice_examples=(
        "A quick stop on your way in, and something extra for you this week.",
        "Thanks for being a neighbor. Here is a little something on us.",
        "Coffee's hot and the line is short.",
    ),
)

BRANDS = (BRINDLEWOOD, HARBOR_SLICE, QUILLFEATHER)
SPEC_BY_SLUG = {b.slug: b for b in BRANDS}


def members_for(spec: BrandSpec, world: str) -> int:
    return spec.members_full if world == "full" else spec.members_small
