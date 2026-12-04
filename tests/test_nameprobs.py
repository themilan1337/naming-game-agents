"""Name probabilities from token logprobs (no network): paths, spellings, prefixes, Monte Carlo."""

import csv
import math

import pytest

from namegame.llm import CloudflareClient
from namegame.nameprobs import mc_name_probs, path_probability, score_names, tokens_from_choice

EOT = "<|eot_id|>"


def table(d):
    """A fake model: prefix -> next-token distribution."""

    def fetch(prefix):
        return list(d[prefix])

    return fetch


def test_one_token_names_and_other():
    fetch = table(
        {
            "": [("maria", 0.7), ("david", 0.2), ("sam", 0.1)],
            "maria": [(EOT, 1.0)],
            "david": [(EOT, 1.0)],
        }
    )
    r = score_names(fetch, ["maria", "david"])
    assert r.p["maria"] == pytest.approx(0.7) and r.p["david"] == pytest.approx(0.2)
    assert r.other == pytest.approx(0.1) and r.calls == 3
    assert r.argmax == "maria"


def test_two_spellings_of_one_name_are_summed():
    # Llama 4 Scout: "maria" is "m"+"aria" (0.9) or "mar"+"ia" (0.1)
    fetch = table(
        {
            "": [("m", 0.9), ("mar", 0.1)],
            "m": [("aria", 1.0)],
            "mar": [("ia", 1.0)],
            "maria": [(EOT, 0.98), (".", 0.02)],
        }
    )
    r = score_names(fetch, ["maria"])
    assert r.p["maria"] == pytest.approx(1.0)  # 0.9 + 0.1, the full stop still ends the answer
    assert r.junk_end == pytest.approx(0.02)
    assert r.other == pytest.approx(0.0, abs=1e-9)


def test_name_that_is_a_prefix_of_another_name():
    fetch = table(
        {
            "": [("jen", 0.6), ("chris", 0.4)],
            "jen": [(EOT, 0.5), ("nifer", 0.5)],
            "jennifer": [(EOT, 1.0)],
            "chris": [(EOT, 1.0)],
        }
    )
    r = score_names(fetch, ["jen", "jennifer", "chris"])
    assert r.p == pytest.approx({"jen": 0.3, "jennifer": 0.3, "chris": 0.4})


def test_capital_letter_and_leading_space_count_as_the_name():
    fetch = table({"": [(" Maria", 0.5), ("maria", 0.5)], "maria": [(EOT, 1.0)]})
    assert score_names(fetch, ["maria"]).p["maria"] == pytest.approx(1.0)


def test_tiny_branches_are_pruned_and_reported():
    fetch = table({"": [("maria", 0.999995), ("david", 0.000005)], "maria": [(EOT, 1.0)]})
    r = score_names(fetch, ["maria", "david"], min_mass=1e-5)
    assert r.lost == pytest.approx(5e-6) and r.p["david"] == 0.0 and r.calls == 2


def test_tokens_and_path_probability_from_an_api_choice():
    choice = {
        "logprobs": {
            "content": [
                {
                    "token": "mar",
                    "logprob": math.log(0.5),
                    "top_logprobs": [
                        {"token": "mar", "logprob": math.log(0.5)},
                        {"token": "m", "logprob": math.log(0.4)},
                    ],
                },
                {"token": EOT, "logprob": math.log(0.8), "top_logprobs": []},
            ]
        }
    }
    assert tokens_from_choice(choice) == [("mar", pytest.approx(0.5)), ("m", pytest.approx(0.4))]
    assert path_probability(choice) == pytest.approx(0.4)
    assert path_probability({"logprobs": None}) is None and tokens_from_choice({}) == []


def test_monte_carlo_counts_and_other():
    r = mc_name_probs(["maria", "Maria.", "david", "I think maria", "sam"], ["maria", "david"])
    assert r.p == {"david": 0.2, "maria": 0.4} and r.other == pytest.approx(0.4)


def test_raw_chat_sends_prefill_and_logprobs_and_charges_only_the_job(tmp_path, monkeypatch):
    monkeypatch.setenv("CF_API_TOKEN", "x")
    ledger = tmp_path / "l.csv"
    # an earlier job already spent 10 USD under another label: with a prefix it must not count
    ledger.write_text(
        "time_utc,label,model,calls,prompt_tokens,completion_tokens,neurons,usd_published,usd_neurons\n"
        "t,other-job,m,1,1,1,1,10.0,10.0\n"
    )
    model = "@cf/meta/llama-3.3-70b-instruct-fp8-fast"
    c = CloudflareClient(
        model,
        ledger=ledger,
        label="yang3-x",
        spend_cap=1.0,
        batch=1,
        rpm=10**6,
        ledger_prefix="yang3-",
        deadline_utc="2999-01-01T00:00:00+00:00",  # the default stop date has passed
    )
    seen = {}

    def fake_post(url, headers, payload):
        seen.update(payload)
        return {
            "choices": [{"message": {"content": "ia"}}],
            "usage": {"prompt_tokens": 100, "completion_tokens": 1},
        }

    monkeypatch.setattr(c, "_post", fake_post)
    data = c.raw_chat("sys", "user", prefill="mar", max_tokens=1, temperature=0, top_logprobs=20)
    assert data["choices"][0]["message"]["content"] == "ia"
    assert seen["logprobs"] is True and seen["top_logprobs"] == 20 and seen["temperature"] == 0
    assert seen["max_tokens"] == 1 and seen["continue_final_message"] is True
    assert seen["add_generation_prompt"] is False
    assert seen["messages"][-1] == {"role": "assistant", "content": "mar"}
    rows = list(csv.DictReader(ledger.open()))
    assert (
        rows[-1]["label"] == "yang3-x" and c._spent < 0.001
    )  # the 10 USD of the other job is not ours
