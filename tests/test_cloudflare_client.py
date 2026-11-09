"""The Workers AI client: price table, ledger rows and the spend cap (no network)."""

import csv

import pytest

from namegame.llm import CF_PRICES, BudgetExceeded, CloudflareClient, make_client

MODEL = "@cf/meta/llama-3.3-70b-instruct-fp8-fast"


def fake_post(url, headers, payload):
    assert payload["model"] == MODEL and payload["max_tokens"] == 16
    return {
        "choices": [{"message": {"content": "maria"}}],
        "usage": {"prompt_tokens": 1000, "completion_tokens": 10, "neurons": 3.0},
    }


def test_unpriced_model_is_refused(monkeypatch):
    monkeypatch.setenv("CF_API_TOKEN", "x")
    with pytest.raises(ValueError):
        CloudflareClient("@cf/not/priced")
    assert isinstance(make_client(f"cloudflare:{MODEL}"), CloudflareClient)


def test_ledger_row_and_cap(tmp_path, monkeypatch):
    monkeypatch.setenv("CF_API_TOKEN", "x")
    ledger = tmp_path / "l.csv"
    c = CloudflareClient(
        MODEL,
        ledger=ledger,
        spend_cap=0.0002,
        batch=1,
        rpm=100000,
        deadline_utc="2999-01-01T00:00:00+00:00",
    )
    monkeypatch.setattr(c, "_post", fake_post)
    text, usage = c.complete_with_usage("sys", "user")
    assert text == "maria" and usage == {"input_tokens": 1000, "output_tokens": 10}
    row = next(csv.DictReader(ledger.open()))
    pin, _, pout = CF_PRICES[MODEL]
    assert float(row["usd_published"]) == pytest.approx((1000 * pin + 10 * pout) / 1e6, abs=1e-6)
    with pytest.raises(BudgetExceeded):  # 0.000315 USD spent, cap 0.0002
        c.complete_with_usage("sys", "user")


def test_requests_use_the_run_endpoint_and_unwrap_result(monkeypatch):
    """28 Nov 2026: /ai/v1/chat/completions answered 429 to every call; /ai/run/<model> did not."""
    import namegame.llm as llm

    monkeypatch.setenv("CF_API_TOKEN", "x")
    seen = {}

    def parent_post(self, url, headers, payload):
        seen["url"], seen["payload"] = url, payload
        return {
            "result": {"choices": [{"message": {"content": "maria"}}], "usage": {}},
            "success": True,
        }

    monkeypatch.setattr(llm._HTTPClient, "_post", parent_post)
    c = CloudflareClient(MODEL, rpm=100000, seed=3, deadline_utc="2999-01-01T00:00:00+00:00")
    text, _ = c.complete_with_usage("sys", "user")
    assert text == "maria"
    assert seen["url"] == f"{llm.CF_RUN_URL}/{MODEL}" and "/ai/run/@cf/" in seen["url"]
    assert seen["payload"]["seed"] == 3 and seen["payload"]["messages"][-1]["content"] == "user"


def test_run_endpoint_error_without_result_is_raised(monkeypatch):
    import namegame.llm as llm

    monkeypatch.setenv("CF_API_TOKEN", "x")
    monkeypatch.setattr(
        llm._HTTPClient,
        "_post",
        lambda self, u, h, p: {"success": False, "errors": [{"code": 5006}], "result": None},
    )
    c = CloudflareClient(MODEL, rpm=100000, deadline_utc="2999-01-01T00:00:00+00:00")
    with pytest.raises(RuntimeError, match="no result"):
        c.complete_with_usage("sys", "user")


def test_legacy_run_response_is_given_the_chat_shape(monkeypatch):
    import namegame.llm as llm

    monkeypatch.setenv("CF_API_TOKEN", "x")
    legacy = {
        "result": {"response": "maria", "usage": {"prompt_tokens": 5, "completion_tokens": 1}},
        "success": True,
    }
    monkeypatch.setattr(llm._HTTPClient, "_post", lambda self, u, h, p: legacy)
    c = CloudflareClient(MODEL, rpm=100000, deadline_utc="2999-01-01T00:00:00+00:00")
    text, usage = c.complete_with_usage("sys", "user")
    assert text == "maria" and usage == {"input_tokens": 5, "output_tokens": 1}


def test_no_call_or_retry_after_the_deadline(monkeypatch):
    """30 Nov 09:45 UTC is the last moment for a Workers AI call, retries of a 429 included."""
    import httpx

    monkeypatch.setenv("CF_API_TOKEN", "x")
    assert CloudflareClient(MODEL).deadline is None  # no stop date unless one is given
    c = CloudflareClient(MODEL, rpm=100000, deadline_utc="2000-01-01T00:00:00+00:00")
    with pytest.raises(BudgetExceeded):  # before the request
        c.complete_with_usage("sys", "user")
    sent = []
    resp = httpx.Response(429, headers={"Retry-After": "0"})
    monkeypatch.setattr(c._http, "post", lambda *a, **k: sent.append(1) or resp)
    with pytest.raises(BudgetExceeded):  # a request already in its 429 loop stops retrying
        c._post("u", {}, {})
    assert len(sent) == 1


def test_perplexity_client_url_prices_and_options(monkeypatch, tmp_path):
    """The Perplexity Orchestrator client reuses the gate, ledger and cap, with its own URL,
    key, prices and reasoning switch."""
    import namegame.llm as llm

    monkeypatch.setenv("PERPLEXITY_API_KEY", "x")
    seen = {}

    def parent_post(self, url, headers, payload):
        seen["url"], seen["payload"], seen["auth"] = url, payload, headers["Authorization"]
        return {"choices": [{"message": {"content": "maria"}}],
                "usage": {"prompt_tokens": 200, "completion_tokens": 3}}  # fmt: skip

    monkeypatch.setattr(llm._HTTPClient, "_post", parent_post)
    ledger = tmp_path / "p.csv"
    c = make_client("perplexity:perplexity/glm-5.3-flash", 1.0, 16, "max_tokens",
                    {"ledger": ledger, "rpm": 100000, "batch": 1, "label": "t"})  # fmt: skip
    assert isinstance(c, llm.PerplexityClient) and c.name == "perplexity:perplexity/glm-5.3-flash"
    text, usage = c.complete_with_usage("sys", "user")
    assert text == "maria" and usage == {"input_tokens": 200, "output_tokens": 3}
    assert seen["url"] == llm.PPLX_URL and seen["auth"] == "Bearer x"
    assert seen["payload"]["reasoning_effort"] == "none" and seen["payload"]["max_tokens"] == 400
    assert seen["payload"]["temperature"] == 1.0
    row = next(csv.DictReader(ledger.open()))
    assert float(row["usd_published"]) == pytest.approx((200 * 0.15 + 3 * 0.50) / 1e6, abs=1e-6)
    with pytest.raises(ValueError):
        llm.PerplexityClient("perplexity/not-priced")
    assert llm.PerplexityClient("perplexity/glm-5.3-flash").deadline is None
    monkeypatch.setenv("PPLX_DEADLINE", "2000-01-01T00:00:00+00:00")
    expired = llm.PerplexityClient("perplexity/glm-5.3-flash")
    with pytest.raises(BudgetExceeded):
        expired.complete_with_usage("sys", "user")
