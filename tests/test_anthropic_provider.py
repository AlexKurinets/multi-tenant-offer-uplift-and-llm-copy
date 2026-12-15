"""Request shape of the live providers, against a stand-in client (no network, no key, no cost)."""
import copy as copylib
import json
from datetime import date
from types import SimpleNamespace

import pytest

from loyaltyml.copywriting.judge import AnthropicJudge
from loyaltyml.copywriting.providers import AnthropicCopyModel, CopyRefused, CopyRequest, schema_for


class StubMessages:
    def __init__(self, text, stop="end_turn"):
        self.text, self.stop, self.calls = text, stop, []

    def create(self, **kwargs):
        self.calls.append(copylib.deepcopy(kwargs))
        return SimpleNamespace(stop_reason=self.stop, stop_details=SimpleNamespace(category="cyber"),
                               content=[SimpleNamespace(type="text", text=self.text)],
                               usage=SimpleNamespace(input_tokens=1200, output_tokens=180))


def client(text, stop="end_turn"):
    m = StubMessages(text, stop)
    return SimpleNamespace(beta=SimpleNamespace(messages=m)), m


def request(**kw):
    base = dict(key="k", brand_slug="brindlewood", brand_name="Brindlewood Coffee",
                voice={"short": "Brindlewood", "signature": ["brew"], "cta": "Order ahead in the app", "avoid": [], "banned": []},
                offer={"title": "$1 off any handcrafted drink", "value_phrase": "$1 off any drink", "amount": 1.0,
                       "offer_type": "amount_off", "items": [], "exclusions": None},
                audience="all members", channels=["email", "sms"], expiry=date(2026, 6, 7), notes="",
                context=["Brindlewood voice guide. Tone: warm."], prompt_version="copy-v3")
    base.update(kw)
    return CopyRequest(**base)


def test_copy_request_uses_structured_outputs_for_the_requested_channels():
    out = {"email": {"subject": "s", "preheader": "p", "body": "b"}, "sms": {"text": "t"}}
    c, m = client(json.dumps(out))
    res = AnthropicCopyModel("claude-opus-5-5", client=c).generate(request(feedback="The previous draft failed: x"))
    call = m.calls[0]
    assert call["model"] == "claude-opus-5-5"
    fmt = call["output_config"]["format"]
    assert fmt["type"] == "json_schema" and fmt["schema"] == schema_for(["email", "sms"])
    assert fmt["schema"]["required"] == ["email", "sms"] and fmt["schema"]["additionalProperties"] is False
    assert call["fallbacks"] == "default" and "server-side-fallback-2026-07-01" in call["betas"]
    user = call["messages"][0]["content"]
    assert "June 7" in user and "Reply STOP to opt out" in user and "The previous draft failed" in user
    assert "voice guide" in user
    assert res.copy == out and res.input_tokens == 1200 and res.model == "claude-opus-5-5"


def test_no_member_data_reaches_the_model():
    c, m = client(json.dumps({"email": {"subject": "", "preheader": "", "body": ""}, "sms": {"text": ""}}))
    AnthropicCopyModel("claude-opus-5-5", client=c).generate(request())
    sent = json.dumps(m.calls[0])
    for field in ("member_key", "member_id", "visits", "margin_per_visit"):
        assert field not in sent


def test_refusal_is_raised_not_parsed():
    c, _ = client("", stop="refusal")
    with pytest.raises(CopyRefused):
        AnthropicCopyModel("claude-opus-5-5", client=c).generate(request())


def test_judge_scores_one_criterion_per_request():
    c, m = client(json.dumps({"passed": False, "quote": "Hurry", "reason": "invented urgency"}))
    v = AnthropicJudge("claude-sonnet-5-5", client=c).score({"sms": {"text": "Hurry"}}, {"title": "t", "value_phrase": "v"},
                                                            {"cta": "x"}, "no_pressure")
    assert v.passed is False and "Hurry" in v.reason
    call = m.calls[0]
    assert call["model"] == "claude-sonnet-5-5"
    assert call["output_config"]["format"]["schema"]["required"] == ["passed", "quote", "reason"]
    assert "urgency" in call["messages"][0]["content"] and "Does the copy sound like" not in call["messages"][0]["content"]
