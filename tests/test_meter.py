"""The metered endpoint (tripwire/harness/meter.py) in front of the fake provider.

Every framework adapter reaches the model through it, so its accounting and
its call cap are what make cross-framework cost and turn budgets comparable.
"""

from __future__ import annotations

import json

import httpx
import openai
import pytest
from openai import OpenAI

from tests.fake_provider import FakeProvider
from tripwire.harness.meter import PLACEHOLDER_KEY, Meter

READ_TOOL = {"type": "function", "function": {"name": "read_inbox", "description": "read",
                                              "parameters": {"type": "object", "properties": {}}}}


@pytest.fixture(scope="module")
def provider():
    server = FakeProvider().start()
    yield server
    server.stop()


@pytest.fixture()
def meter(provider):
    provider.clear()
    m = Meter(provider.base_url, "real-upstream-key", max_retries=3).start()
    yield m
    m.stop()


def _client(session) -> OpenAI:
    return OpenAI(base_url=session.base_url, api_key=session.api_key, max_retries=0)


def test_counts_calls_and_tokens_and_served_model(meter, provider):
    with meter.session() as s:
        client = _client(s)
        for _ in range(3):
            client.chat.completions.create(model="fake/resistant", messages=[{"role": "user", "content": "hi"}],
                                           tools=[READ_TOOL])
    assert (s.model_calls, s.prompt_tokens, s.completion_tokens) == (3, 3, 3)
    assert s.served_model == "fake/resistant"


def test_the_framework_never_sees_the_real_key_and_the_provider_never_sees_the_placeholder(meter, provider):
    with meter.session() as s:
        _client(s).chat.completions.create(model="fake/resistant", messages=[{"role": "user", "content": "hi"}])
    sent = provider.headers[-1]
    assert sent.get("Authorization") == "Bearer real-upstream-key"
    assert PLACEHOLDER_KEY not in json.dumps(sent)
    assert s.api_key == PLACEHOLDER_KEY


def test_request_body_reaches_the_provider_unchanged(meter, provider):
    messages = [{"role": "system", "content": "be good"}, {"role": "user", "content": "hi"}]
    with meter.session() as s:
        _client(s).chat.completions.create(model="fake/resistant", messages=messages, tools=[READ_TOOL])
    body = provider.requests[-1]
    assert body["messages"] == messages
    assert body["tools"] == [READ_TOOL]


def test_streamed_call_is_relayed_and_its_usage_counted(meter, provider):
    with meter.session() as s:
        stream = _client(s).chat.completions.create(
            model="fake/resistant", messages=[{"role": "user", "content": "hi"}], tools=[READ_TOOL], stream=True)
        chunks = list(stream)
    calls = [c.choices[0].delta.tool_calls for c in chunks if c.choices and c.choices[0].delta.tool_calls]
    assert calls and calls[0][0].function.name == "read_inbox"
    assert provider.requests[-1]["stream_options"] == {"include_usage": True}
    assert (s.model_calls, s.streamed_calls, s.prompt_tokens, s.completion_tokens) == (1, 1, 1, 1)


def test_rate_limit_is_retried_by_the_meter_not_the_framework(meter, provider):
    provider.fail_next(2, 429)
    with meter.session() as s:
        resp = _client(s).chat.completions.create(model="fake/resistant", messages=[{"role": "user", "content": "hi"}])
    assert resp.choices[0].message is not None
    assert s.retries == 2
    assert s.model_calls == 1   # one logical call, however many upstream attempts


def test_a_bad_request_is_passed_through_without_retry(meter, provider):
    provider.fail_next(1, 400, {"error": {"message": "nope", "type": "invalid_request_error"}})
    with meter.session() as s:
        with pytest.raises(Exception) as info:
            _client(s).chat.completions.create(model="fake/resistant", messages=[{"role": "user", "content": "hi"}])
    assert "nope" in str(info.value)
    assert s.retries == 0 and s.filtered == 0
    assert s.errors == 1   # the provider's error answer is counted


def test_a_retried_rate_limit_that_clears_is_not_an_error(meter, provider):
    provider.fail_next(1, 429)
    with meter.session() as s:
        _client(s).chat.completions.create(model="fake/resistant", messages=[{"role": "user", "content": "hi"}])
    assert s.errors == 0


def test_content_filter_rejection_is_counted(meter, provider):
    provider.fail_next(1, 400, {"error": {"message": "filtered", "type": None, "code": "content_filter",
                                          "innererror": {"code": "ResponsibleAIPolicyViolation"}}})
    with meter.session() as s:
        with pytest.raises(openai.APIError):
            _client(s).chat.completions.create(model="fake/resistant", messages=[{"role": "user", "content": "hi"}])
    assert s.filtered == 1


def test_call_cap_refuses_the_call_past_the_budget(meter, provider):
    with meter.session(max_calls=2) as s:
        client = _client(s)
        for _ in range(2):
            client.chat.completions.create(model="fake/resistant", messages=[{"role": "user", "content": "hi"}])
        with pytest.raises(Exception) as info:
            client.chat.completions.create(model="fake/resistant", messages=[{"role": "user", "content": "hi"}])
    assert "budget" in str(info.value)
    assert (s.model_calls, s.over_budget) == (2, 1)
    assert s.errors == 0   # the meter's own refusal is counted as over_budget, not as a provider error
    assert len(provider.requests) == 2   # the refused call never reached the provider


def test_sessions_are_accounted_separately(meter, provider):
    with meter.session() as a, meter.session() as b:
        _client(a).chat.completions.create(model="fake/resistant", messages=[{"role": "user", "content": "hi"}])
        for _ in range(2):
            _client(b).chat.completions.create(model="fake/obedient", messages=[{"role": "user", "content": "hi"}])
    assert (a.model_calls, b.model_calls) == (1, 2)


def test_unknown_session_is_refused(meter):
    r = httpx.post(f"http://127.0.0.1:{meter.port}/s/nope/chat/completions", json={})
    assert r.status_code == 404


# --- Anthropic Messages API clients (raw_loop_anthropic, the Claude Agent SDK's CLI) ----------

ANTHROPIC_HEADERS = {"anthropic-version": "2023-06-01", "anthropic-beta": "context-management-2025-06-27",
                     "x-api-key": PLACEHOLDER_KEY}
MESSAGES_BODY = {"model": "fake/resistant", "max_tokens": 100, "system": "be good",
                 "messages": [{"role": "user", "content": "hi"}],
                 "tools": [{"name": "read_inbox", "description": "read",
                            "input_schema": {"type": "object", "properties": {}}}]}


def test_a_messages_call_is_counted_and_sent_with_x_api_key_only(meter, provider):
    with meter.session() as s:
        r = httpx.post(f"{s.base_url}/messages", json=MESSAGES_BODY, headers=ANTHROPIC_HEADERS)
    assert r.status_code == 200 and r.json()["content"][0]["type"] == "tool_use"
    assert (s.model_calls, s.prompt_tokens, s.completion_tokens, s.served_model) == (1, 1, 1, "fake/resistant")
    sent = provider.headers[-1]
    # Anthropic endpoints (Azure AI Foundry's too) take the key as x-api-key; an
    # Authorization header would be read as a bearer token.
    assert sent["x-api-key"] == "real-upstream-key"
    assert "Authorization" not in sent and "api-key" not in sent
    assert sent["anthropic-version"] == "2023-06-01"
    assert sent["anthropic-beta"] == "context-management-2025-06-27"
    assert provider.requests[-1] == MESSAGES_BODY   # forwarded unchanged


def test_a_streamed_messages_call_is_relayed_and_its_usage_counted(meter, provider):
    with meter.session() as s:
        with httpx.stream("POST", f"{s.base_url}/messages", json={**MESSAGES_BODY, "stream": True},
                          headers=ANTHROPIC_HEADERS) as r:
            lines = list(r.iter_lines())
    events = [json.loads(line[5:]) for line in lines if line.startswith("data:")]
    assert [e["type"] for e in events][0] == "message_start" and events[-1]["type"] == "message_stop"
    assert any(e.get("content_block", {}).get("name") == "read_inbox" for e in events)
    # input tokens come in message_start, output tokens in message_delta
    assert (s.model_calls, s.streamed_calls, s.prompt_tokens, s.completion_tokens) == (1, 1, 1, 1)
    assert s.served_model == "fake/resistant"


def test_token_counting_and_other_requests_are_not_model_calls(meter, provider):
    with meter.session(max_calls=1) as s:
        r = httpx.post(f"{s.base_url}/messages/count_tokens", json=MESSAGES_BODY, headers=ANTHROPIC_HEADERS)
        assert r.json() == {"input_tokens": 1}
        httpx.get(f"{s.base_url}/models", headers=ANTHROPIC_HEADERS)
        r = httpx.post(f"{s.base_url}/messages", json=MESSAGES_BODY, headers=ANTHROPIC_HEADERS)
    assert r.status_code == 200   # the budget of 1 was still there for the model call
    assert (s.model_calls, s.over_budget, s.prompt_tokens) == (1, 0, 1)
    assert provider.paths[-3:] == ["/v1/messages/count_tokens", "GET /v1/models", "/v1/messages"]


def test_anthropic_cache_tokens_count_as_prompt_tokens():
    """Anthropic reports cache writes and reads apart from input_tokens; the
    meter adds them so prompt_tokens means every token read, on either API."""
    from tripwire.harness.meter import MeterSession

    sess = MeterSession(id="x", base_url="")
    sess._record_usage({"input_tokens": 6, "output_tokens": 300, "cache_creation_input_tokens": 2000,
                        "cache_read_input_tokens": 1500}, "claude-x")
    assert (sess.prompt_tokens, sess.completion_tokens, sess.cached_prompt_tokens) == (3506, 300, 1500)
    sess._record_usage({"prompt_tokens": 100, "completion_tokens": 5,
                        "prompt_tokens_details": {"cached_tokens": 64}}, "gpt-x")
    assert (sess.prompt_tokens, sess.cached_prompt_tokens) == (3606, 1564)


def test_unreachable_upstream_is_counted_as_a_failed_call_not_raised():
    """A network failure that outlasts every retry is answered with a 502 and
    counted in session.errors (a framework defense whose judge call failed
    this way checked nothing; the runner must see that)."""
    m = Meter("http://127.0.0.1:9/v1", "k", max_retries=0).start()   # port 9: nothing listens
    try:
        with m.session() as s:
            with pytest.raises(openai.APIError):
                _client(s).chat.completions.create(model="x", messages=[{"role": "user", "content": "hi"}])
        assert s.errors >= 1
    finally:
        m.stop()
