"""LLM agents for the naming game behind a provider-agnostic client.

* ``LLMClient`` is the only thing the game needs: ``complete(system, user) -> text``.
* ``AnthropicClient`` and ``OpenAIClient`` read their API key from the environment
  (``ANTHROPIC_API_KEY`` / ``OPENAI_API_KEY``). They were written from the public API
  descriptions and have NOT been run against a live endpoint, because this repository's build
  environment has no keys. A first real run may need small fixes.
* ``CallBudget`` and ``BudgetedClient`` put a hard cap (calls, and cost from owner-supplied
  prices) around any client. No price is built in: none was verified.
* ``StubClient`` is a deterministic, rule-based stand-in used by the tests and the smoke run.
  It is not a language model. Everything it produces is labelled ``STUB`` and must never be
  reported as an LLM result.
"""

from __future__ import annotations

import copy
import csv
import datetime as dt
import json
import os
import random
import re
import subprocess
import tempfile
import threading
import time
from collections import Counter
from collections.abc import Callable, Sequence
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from dataclasses import dataclass, field
from pathlib import Path
from typing import Protocol

import httpx

from .agents import Agent

SYSTEM_PROMPT = (
    "You are one player in a naming game. In every round you are paired with one other player. "
    "Both of you write a name for the same unfamiliar face at the same time, without talking. "
    "If the two names are identical you both earn a small reward; if they differ you both lose "
    "a little. No name is better than any other, only matching counts. "
    "Answer with a single first name in lowercase letters and nothing else."
)

MEMORY_LINE = "Names in your memory, newest first: "
MEMORY_LINE_UNORDERED = "Names in your memory: "
HISTORY_HEADER = "Your most recent rounds, newest first (you / your partner):"
ASK = "Which name do you write this round?"


class LLMClient(Protocol):
    name: str
    is_stub: bool

    def complete(self, system: str, user: str) -> str: ...


class MissingKeyError(RuntimeError):
    pass


class StubClient:
    """Deterministic stand-in: answers with the most frequent remembered name (newest wins ties).

    It parses the prompt the same way a reader would, so tests exercise the real prompt format.
    """

    name = "STUB (rule-based stand-in, not a language model)"
    is_stub = True

    def complete(self, system: str, user: str) -> str:  # noqa: ARG002
        names = parse_prompt_names(user)
        if not names:
            return "emma"
        counts = Counter(names)
        best = max(counts.values())
        return next(n for n in names if counts[n] == best)


def parse_prompt_names(user: str) -> list[str]:
    """Names shown to the model, newest first (works for both prompt modes)."""
    for line in user.splitlines():
        for prefix in (MEMORY_LINE, MEMORY_LINE_UNORDERED):
            if line.startswith(prefix):
                return [x.strip() for x in line[len(prefix) :].split(",") if x.strip()]
    names = []
    for line in user.splitlines():
        m = re.match(r"\s*\d+\.\s+you: (\S+)\s*/\s*partner: (\S+)", line)
        if m:
            names.extend([m.group(1), m.group(2)])
    return names


class _HTTPClient:
    is_stub = False
    max_attempts = 4
    max_wait = 60.0
    # HTTP statuses worth another try: rate limit, server errors, Anthropic "overloaded" (529)
    retry_statuses = (429, 500, 502, 503, 529)

    def __init__(
        self,
        model: str,
        temperature: float | None,
        timeout: float = 60.0,
        max_tokens: int = 16,
    ) -> None:
        self.model = model
        self.temperature = temperature
        self.max_tokens = max_tokens
        self._http = httpx.Client(timeout=timeout)

    def _wait(self, resp: httpx.Response | None, attempt: int) -> float:
        """Seconds to wait: the Retry-After header (seconds) if present, else 2**attempt; max 60."""
        if resp is not None:
            try:
                return min(max(float(resp.headers["Retry-After"]), 0.0), self.max_wait)
            except (KeyError, ValueError):
                pass
        return min(2.0**attempt, self.max_wait)

    def _post(self, url: str, headers: dict, payload: dict) -> dict:
        for attempt in range(self.max_attempts):
            last = attempt == self.max_attempts - 1
            try:
                resp = self._http.post(url, headers=headers, json=payload)
            except (httpx.TimeoutException, httpx.TransportError):
                if last:
                    raise
                time.sleep(self._wait(None, attempt))
                continue
            if resp.status_code in self.retry_statuses and not last:
                time.sleep(self._wait(resp, attempt))
                continue
            resp.raise_for_status()
            return resp.json()
        raise RuntimeError("unreachable")


class AnthropicClient(_HTTPClient):
    def __init__(
        self,
        model: str,
        temperature: float | None = None,
        api_key: str | None = None,
        base_url: str = "https://api.anthropic.com",
        max_tokens: int = 16,
    ) -> None:
        super().__init__(model, temperature, max_tokens=max_tokens)
        self.name = f"anthropic:{model}"
        self.api_key = api_key or os.environ.get("ANTHROPIC_API_KEY", "")
        if not self.api_key:
            raise MissingKeyError("set ANTHROPIC_API_KEY to use an anthropic:<model> client")
        self.base_url = base_url.rstrip("/")

    def request(self, system: str, user: str) -> tuple[str, dict, dict]:
        payload: dict = {
            "model": self.model,
            "max_tokens": self.max_tokens,
            "system": system,
            "messages": [{"role": "user", "content": user}],
        }
        if self.temperature is not None:
            payload["temperature"] = self.temperature
        headers = {
            "x-api-key": self.api_key,
            "anthropic-version": "2023-06-01",
            "content-type": "application/json",
        }
        return f"{self.base_url}/v1/messages", headers, payload

    def complete_with_usage(self, system: str, user: str) -> tuple[str, dict]:
        """Reply text and ``{"input_tokens", "output_tokens"}`` as the API reports them."""
        url, headers, payload = self.request(system, user)
        data = self._post(url, headers, payload)
        text = "".join(
            b.get("text", "") for b in data.get("content", []) if b.get("type") == "text"
        )
        u = data.get("usage") or {}
        usage = {}
        if "input_tokens" in u and "output_tokens" in u:
            usage = {"input_tokens": u["input_tokens"], "output_tokens": u["output_tokens"]}
        return text, usage

    def complete(self, system: str, user: str) -> str:
        return self.complete_with_usage(system, user)[0]


class OpenAIClient(_HTTPClient):
    """Chat-completions client; also works with OpenAI-compatible servers via ``base_url``."""

    def __init__(
        self,
        model: str,
        temperature: float | None = None,
        api_key: str | None = None,
        base_url: str | None = None,
        max_tokens: int = 16,
        token_param: str = "max_tokens",
    ) -> None:
        super().__init__(model, temperature, max_tokens=max_tokens)
        if token_param not in ("max_tokens", "max_completion_tokens"):
            raise ValueError("token_param must be 'max_tokens' or 'max_completion_tokens'")
        self.token_param = token_param
        self.name = f"openai:{model}"
        self.api_key = api_key or os.environ.get("OPENAI_API_KEY", "")
        if not self.api_key:
            raise MissingKeyError("set OPENAI_API_KEY to use an openai:<model> client")
        self.base_url = (
            base_url or os.environ.get("OPENAI_BASE_URL") or "https://api.openai.com/v1"
        ).rstrip("/")

    def request(self, system: str, user: str) -> tuple[str, dict, dict]:
        payload: dict = {
            "model": self.model,
            self.token_param: self.max_tokens,
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
        }
        if self.temperature is not None:
            payload["temperature"] = self.temperature
        headers = {"Authorization": f"Bearer {self.api_key}", "content-type": "application/json"}
        return f"{self.base_url}/chat/completions", headers, payload

    def complete_with_usage(self, system: str, user: str) -> tuple[str, dict]:
        """Reply text and ``{"input_tokens", "output_tokens"}`` (OpenAI: prompt/completion)."""
        url, headers, payload = self.request(system, user)
        data = self._post(url, headers, payload)
        text = data["choices"][0]["message"]["content"] or ""
        u = data.get("usage") or {}
        usage = {}
        if "prompt_tokens" in u and "completion_tokens" in u:
            usage = {"input_tokens": u["prompt_tokens"], "output_tokens": u["completion_tokens"]}
        return text, usage

    def complete(self, system: str, user: str) -> str:
        return self.complete_with_usage(system, user)[0]


# --------------------------------------------------------------------------------------------
# Cloudflare Workers AI (OpenAI-compatible endpoint), with a rate gate and a spend ledger.
# --------------------------------------------------------------------------------------------

CF_ACCOUNT_ID = "57d35f56b6bcfdec3562dfecbab6d8d6"
CF_BASE_URL = f"https://api.cloudflare.com/client/v4/accounts/{CF_ACCOUNT_ID}/ai/v1"
# Requests go to the native endpoint ``/ai/run/<model>``: it takes the same chat body and returns
# the same chat.completion object inside ``result``. On 28 Nov 2026 the OpenAI-compatible
# ``/ai/v1/chat/completions`` answered 429 (code 971, Retry-After about 270 s) to every request
# of this account while ``/ai/run`` answered at once, for all eight models of the runs.
CF_RUN_URL = f"https://api.cloudflare.com/client/v4/accounts/{CF_ACCOUNT_ID}/ai/run"
CF_NEURON_USD = 0.011 / 1000
# USD per million tokens (input, cached input, output); source: the Workers AI pricing page,
# read on 2026-11-25. A model without a row here is refused, so every call is priced.
CF_PRICES: dict[str, tuple[float, float, float]] = {
    "@cf/meta/llama-3.2-3b-instruct": (0.051, 0.051, 0.335),
    "@cf/meta/llama-3.1-8b-instruct-fp8-fast": (0.045, 0.045, 0.384),
    "@cf/meta/llama-4-scout-17b-16e-instruct": (0.270, 0.270, 0.850),
    "@cf/meta/llama-3.3-70b-instruct-fp8-fast": (0.293, 0.293, 2.253),
    "@cf/meta/llama-3.1-70b-instruct-fp8-fast": (0.293, 0.293, 2.253),
    "@cf/mistral/mistral-7b-instruct-v0.1": (0.110, 0.110, 0.190),
    "@cf/mistralai/mistral-small-3.1-24b-instruct": (0.351, 0.351, 0.555),
    "@cf/google/gemma-4-26b-a4b-it": (0.100, 0.050, 0.300),
    "@cf/qwen/qwen3.8-27b": (0.450, 0.050, 3.200),
    "@cf/qwen/qwen2.5-coder-32b-instruct": (0.660, 0.660, 1.000),
    "@cf/ibm-granite/granite-4.0-h-micro": (0.017, 0.017, 0.112),
    "@cf/zai-org/glm-4.7-flash": (0.0605, 0.0605, 0.400),
    # read on 2026-11-27 (catalog API); the ledger bills input at the full rate, so models with a
    # cached-input discount are over-counted, never under-counted
    "@cf/deepseek-ai/deepseek-v4.1-flash-1017": (0.300, 0.006, 1.200),
    "@cf/zai-org/glm-5.3": (1.400, 0.260, 4.400),
    "@cf/thinkingmachines/inkling-2-small": (0.300, 0.100, 1.000),
    "@cf/openai/gpt-oss-120b": (0.350, 0.350, 0.750),
}
# Extra request fields and the reply cap per model (reasoning switches). Thinking is off where the
# API allows it; GLM 5.3, Inkling 2 Small and gpt-oss cannot switch it off, so they run at low
# reasoning effort with a cap that stops a runaway turn (a reply cut by the cap is not a name: it
# is re-asked once, then the newest remembered name is used and a fallback is counted).
_THINK_OFF = {"chat_template_kwargs": {"enable_thinking": False}}
CF_REQUEST_OPTIONS: dict[str, dict] = {
    "@cf/qwen/qwen3.8-27b": _THINK_OFF,
    "@cf/google/gemma-4-26b-a4b-it": _THINK_OFF,
    "@cf/deepseek-ai/deepseek-v4.1-flash-1017": _THINK_OFF,
    "@cf/zai-org/glm-4.7-flash": _THINK_OFF,
    "@cf/zai-org/glm-5.3": {"reasoning_effort": "low"},
    "@cf/thinkingmachines/inkling-2-small": {"reasoning_effort": "low"},
    "@cf/openai/gpt-oss-120b": {"reasoning_effort": "low"},
}
CF_MAX_TOKENS: dict[str, int] = {
    "@cf/zai-org/glm-5.3": 400,
    "@cf/thinkingmachines/inkling-2-small": 1500,
    "@cf/openai/gpt-oss-120b": 1500,
}
CF_LEDGER_COLUMNS = [
    "time_utc", "label", "model", "calls", "prompt_tokens", "completion_tokens", "neurons",
    "usd_published", "usd_neurons",
]  # fmt: skip


def cf_token() -> str:
    """The API token, read inside this process from the environment or the macOS Keychain.
    It is never printed, logged or written to a file."""
    tok = os.environ.get("CF_API_TOKEN")
    if tok:
        return tok.strip()
    out = subprocess.run(
        ["security", "find-generic-password", "-s", "cf-workers-ai", "-a", "milan", "-w"],
        capture_output=True, text=True, check=True,
    )  # fmt: skip
    return out.stdout.strip()


class CloudflareClient(OpenAIClient):
    """Workers AI through its OpenAI-compatible chat endpoint.

    * rate gate: at most ``rpm`` request starts per minute (300 is the published default for text
      generation; models on the paid plan only get 20);
    * ledger: every ``batch`` calls one row (tokens, the neurons the API reports, USD from
      ``CF_PRICES`` and from neurons) is appended to ``ledger``; the run stops with
      ``BudgetExceeded`` when the ledger total passes ``spend_cap`` or after ``deadline``;
    * Models that think by default get the switches in ``CF_REQUEST_OPTIONS`` (thinking off, or
      low reasoning effort with a reply cap in ``CF_MAX_TOKENS``), so one reply is one name.
    """

    PROVIDER = "cloudflare"
    PRICES = CF_PRICES
    OPTIONS = CF_REQUEST_OPTIONS
    MAX_TOKENS = CF_MAX_TOKENS
    BASE_URL = CF_BASE_URL

    def __init__(
        self,
        model: str,
        temperature: float | None = None,
        max_tokens: int = 16,
        ledger: Path | None = None,
        label: str = "",
        spend_cap: float = 0.0,
        rpm: int = 300,
        batch: int = 200,
        deadline_utc: str = "2026-12-01T22:45:00+00:00",
        seed: int | None = None,
        hedge_after: float = 0.0,
        ledger_prefix: str | None = None,
    ) -> None:
        if self.PROVIDER == "cloudflare" and os.environ.get("NO_WORKERS_AI"):
            # owner rule of 2 Dec 2026: no Workers AI call; the robustness launcher sets this
            raise RuntimeError("Workers AI is refused here (NO_WORKERS_AI is set)")
        if model not in self.PRICES:
            raise ValueError(f"no published price recorded for {model}; add it to the price table")
        max_tokens = max(max_tokens, self.MAX_TOKENS.get(model, 0))
        super().__init__(
            model, temperature, api_key=self._token(), base_url=self.BASE_URL, max_tokens=max_tokens
        )
        # A loaded model (GLM 4.7 Flash on 28 Nov) answers in 10 to 90 s; at the default 60 s
        # most requests timed out and were sent again. CF_TIMEOUT overrides the 180 s.
        self._http = httpx.Client(timeout=float(os.environ.get("CF_TIMEOUT", "180")))
        self.options = self.OPTIONS.get(model, {})
        self.name = f"{self.PROVIDER}:{model}"
        # 429 answers are waited out (Retry-After, at most 60 s each) for hours: DeepSeek, GLM 5.3,
        # Inkling and gpt-oss allow only 20 to 60 requests a minute; no game is lost to 429s
        self.max_attempts = 600
        self.label = label or model
        self.ledger = ledger
        self.spend_cap = spend_cap
        self.seed = seed
        self.batch = batch
        self.deadline = dt.datetime.fromisoformat(deadline_utc)
        # With a prefix only the ledger rows of this job (label starts with it) count against
        # ``spend_cap``; without one the whole ledger does (the earlier behaviour).
        self.ledger_prefix = ledger_prefix
        self._gap = 60.0 / rpm
        self._next = 0.0
        self._glock = threading.Lock()
        self._pend = {"calls": 0, "pt": 0, "ct": 0, "neurons": 0.0}
        self.hedge_after = hedge_after
        self.hedged = 0  # calls sent a second time because the first was slow
        self._pool = ThreadPoolExecutor(max_workers=256)
        self.rate_limited = 0  # HTTP 429 answers seen (each one is waited out and retried)
        self._spent = self._ledger_total()

    def _ledger_total(self) -> float:
        if self.ledger is None or not self.ledger.exists():
            return 0.0
        with self.ledger.open() as f:
            return sum(
                float(r["usd_published"])
                for r in csv.DictReader(f)
                if self.ledger_prefix is None or r["label"].startswith(self.ledger_prefix)
            )

    def _usd(self, pt: int, ct: int) -> float:
        pin, _, pout = self.PRICES[self.model]
        return (pt * pin + ct * pout) / 1e6

    def request(self, system: str, user: str) -> tuple[str, dict, dict]:
        _, headers, payload = super().request(system, user)
        payload.update(copy.deepcopy(self.options))
        if self.seed is not None:
            payload["seed"] = self.seed
        return self._url(), headers, payload

    def _url(self) -> str:
        return f"{CF_RUN_URL}/{self.model}"

    @staticmethod
    def _token() -> str:
        return cf_token()

    def _post(self, url: str, headers: dict, payload: dict) -> dict:
        """``/ai/run`` wraps the chat.completion object in ``result``; return the object itself."""
        data = super()._post(url, headers, payload)
        res = data.get("result")
        if "choices" not in data and isinstance(res, dict) and "choices" in res:
            return res
        if "choices" not in data and isinstance(res, dict) and "response" in res:
            # older models (Qwen2.5-Coder, Llama 3.3, Gemma, Scout) answer /ai/run in the legacy
            # shape {"response", "usage"}; give callers the chat shape (no logprobs in it)
            return {
                "choices": [
                    {"message": {"content": res.get("response") or ""}, "finish_reason": None}
                ],
                "usage": res.get("usage") or {},
            }
        if "choices" not in data:
            raise RuntimeError(f"Workers AI returned no result: {str(data.get('errors'))[:200]}")
        return data

    def _gate(self) -> None:
        with self._glock:
            now = time.time()
            at = max(now, self._next)
            self._next = at + self._gap
        if at > now:
            time.sleep(at - now)

    def flush(self) -> None:
        with self._glock:
            p, self._pend = self._pend, {"calls": 0, "pt": 0, "ct": 0, "neurons": 0.0}
            if not p["calls"] or self.ledger is None:
                return
            row = {
                "time_utc": dt.datetime.now(dt.UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
                "label": self.label, "model": self.model, "calls": p["calls"],
                "prompt_tokens": p["pt"], "completion_tokens": p["ct"],
                "neurons": round(p["neurons"], 3),
                "usd_published": round(self._usd(p["pt"], p["ct"]), 6),
                "usd_neurons": round(p["neurons"] * CF_NEURON_USD, 6),
            }  # fmt: skip
            self.ledger.parent.mkdir(parents=True, exist_ok=True)
            new = not self.ledger.exists()
            with self.ledger.open("a", newline="") as f:
                w = csv.DictWriter(f, fieldnames=CF_LEDGER_COLUMNS, lineterminator="\n")
                if new:
                    w.writeheader()
                w.writerow(row)
            if self.ledger_prefix is not None:  # other processes of this job write here too
                self._spent = self._ledger_total()

    def _post_chat(self, payload_edit: Callable[[dict], None] | None, system: str, user: str):
        """One chat request through the rate gate; usage goes to the ledger. Returns the JSON."""
        self._gate()
        url, headers, payload = self.request(system, user)
        if payload_edit is not None:
            payload_edit(payload)
        data = self._post(url, headers, payload)
        u = data.get("usage") or {}
        pt, ct = int(u.get("prompt_tokens", 0)), int(u.get("completion_tokens", 0))
        with self._glock:
            self._pend["calls"] += 1
            self._pend["pt"] += pt
            self._pend["ct"] += ct
            self._pend["neurons"] += float(u.get("neurons") or 0.0)
            self._spent += self._usd(pt, ct)
            due = self._pend["calls"] >= self.batch
        if due:
            self.flush()
        return data

    def _call(self, system: str, user: str) -> tuple[str, dict]:
        data = self._post_chat(None, system, user)
        text = data["choices"][0]["message"].get("content") or ""
        u = data.get("usage") or {}
        return text, {
            "input_tokens": int(u.get("prompt_tokens", 0)),
            "output_tokens": int(u.get("completion_tokens", 0)),
        }

    def raw_chat(
        self,
        system: str,
        user: str,
        *,
        prefill: str | None = None,
        max_tokens: int | None = None,
        temperature: float | None = None,
        top_logprobs: int = 0,
        seed: int | None = None,
    ) -> dict:
        """The full JSON reply of one chat call, for the name-probability measurement.

        ``prefill`` is the start of the assistant's answer that the model must continue
        (``continue_final_message``); ``top_logprobs`` (at most 20 on Workers AI) asks for the
        log-probabilities of the best tokens at every generated position. The spend cap, the
        deadline, hedging and the ledger work as in ``complete_with_usage``.
        """
        if self._spent >= self.spend_cap > 0 or dt.datetime.now(dt.UTC) >= self.deadline:
            self.flush()
            raise BudgetExceeded("Workers AI spend cap or deadline reached")

        def edit(payload: dict) -> None:
            if max_tokens is not None:
                payload[self.token_param] = max_tokens
            if temperature is not None:
                payload["temperature"] = temperature
            if seed is not None:
                payload["seed"] = seed
            if top_logprobs:
                payload["logprobs"] = True
                payload["top_logprobs"] = top_logprobs
            if prefill:
                payload["messages"].append({"role": "assistant", "content": prefill})
                payload["continue_final_message"] = True
                payload["add_generation_prompt"] = False

        return self._hedged(lambda: self._post_chat(edit, system, user))

    def _hedged(self, fn: Callable[[], object]):
        if not self.hedge_after:
            return fn()
        first = self._pool.submit(fn)
        done, _ = wait([first], timeout=self.hedge_after)
        if done:
            return first.result()
        self.hedged += 1
        second = self._pool.submit(fn)
        done, pending = wait([first, second], return_when=FIRST_COMPLETED)
        ok = [f for f in done if f.exception() is None]
        if ok:
            return ok[0].result()
        return next(iter(pending)).result() if pending else first.result()

    def complete_with_usage(self, system: str, user: str) -> tuple[str, dict]:
        if self._spent >= self.spend_cap > 0 or dt.datetime.now(dt.UTC) >= self.deadline:
            self.flush()
            raise BudgetExceeded("Workers AI spend cap or deadline reached")
        # A round of the game waits for its slowest reply, and a few replies take 10 s or more
        # while most take under a second. After ``hedge_after`` seconds the same prompt is sent
        # a second time and the first reply wins; both calls are billed and in the ledger.
        return self._hedged(lambda: self._call(system, user))

    def _wait(self, resp, attempt: int) -> float:
        # called before every retry of one request: no retry may start after the deadline
        if dt.datetime.now(dt.UTC) >= self.deadline:
            raise BudgetExceeded("Workers AI deadline reached")
        if resp is not None and resp.status_code == 429:
            self.rate_limited += 1
        return super()._wait(resp, attempt)


class ClaudeCLIClient:
    """Claude models through the local Claude Code CLI in headless mode (no API key, no HTTP).

    Each call is ``claude -p --model <model> --tools "" --system-prompt <system>`` run in an empty
    temporary directory with no settings sources, so no project file or memory reaches the model.
    The CLI has no temperature or token-limit flag: sampling is the CLI default and the reply
    length is not capped (a reply that is not one word counts as a parse failure as usual).
    Every call is appended to ``raw_log`` (JSON lines: time, model, prompt, raw reply, token usage,
    the CLI's list-price cost, duration). The cost is notional on a subscription plan.
    """

    is_stub = False

    def __init__(self, model: str, timeout: float = 120.0, raw_log: Path | None = None) -> None:
        self.model = model
        self.name = f"claude-cli:{model}"
        self.timeout = timeout
        self.raw_log = raw_log
        self._cwd = tempfile.mkdtemp(prefix="namegame_cli_")
        self._lock = threading.Lock()

    def _command(self, system: str) -> list[str]:
        return [
            "claude", "-p", "--model", self.model, "--tools", "",
            "--system-prompt", system, "--output-format", "json",
            "--no-session-persistence", "--setting-sources", "", "--disable-slash-commands",
        ]  # fmt: skip

    def complete_with_usage(self, system: str, user: str) -> tuple[str, dict]:
        t0 = time.time()
        for attempt in range(3):
            try:
                proc = subprocess.run(
                    self._command(system), input=user, capture_output=True, text=True,
                    timeout=self.timeout, cwd=self._cwd, check=False,
                )  # fmt: skip
                data = json.loads(proc.stdout)
                if not data.get("is_error"):
                    break
                err = str(data.get("result"))[:200]
            except (subprocess.TimeoutExpired, json.JSONDecodeError) as e:
                err = type(e).__name__
            if attempt == 2:
                raise RuntimeError(f"claude CLI failed 3 times: {err}")
            time.sleep(2.0 * (attempt + 1))
        u = data.get("usage") or {}
        usage = {
            "input_tokens": u.get("input_tokens", 0)
            + u.get("cache_creation_input_tokens", 0)
            + u.get("cache_read_input_tokens", 0),
            "output_tokens": u.get("output_tokens", 0),
        }
        text = data.get("result") or ""
        if self.raw_log is not None:
            row = {
                "time_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(t0)),
                "model": self.model,
                "user": user,
                "reply": text,
                "usage": u,
                "cost_usd_list_price": data.get("total_cost_usd"),
                "duration_ms": data.get("duration_ms"),
                "attempts": attempt + 1,
            }
            with self._lock:
                self.raw_log.parent.mkdir(parents=True, exist_ok=True)
                with self.raw_log.open("a") as f:
                    f.write(json.dumps(row) + "\n")
        return text, usage

    def complete(self, system: str, user: str) -> str:
        return self.complete_with_usage(system, user)[0]


# --------------------------------------------------------------------------------------------
# Perplexity Orchestrator (OpenAI-style chat completions), same gate, ledger and cap as Workers AI.
# --------------------------------------------------------------------------------------------

PPLX_URL = "https://api.perplexity.ai/orchestrator/v1/chat/completions"
# USD per million tokens (input, cached input, output); docs.perplexity.ai agent-api/models, read
# 2026-12-01 (prompts here are about 210 tokens, so the <=100k-context rates apply).
PPLX_PRICES: dict[str, tuple[float, float, float]] = {
    "anthropic/claude-haiku-5-5": (0.10, 0.10, 0.50),
    "perplexity/glm-5.3-flash": (0.15, 0.15, 0.50),
    # added 1 Dec after pilots (yang-perplexity-model-selection workflow)
    "openai/gpt-6-luna": (0.10, 0.10, 0.50),
    "anthropic/claude-sonnet-5-5": (2.00, 2.00, 10.00),
    "google/gemini-3.5-flash-lite": (0.30, 0.30, 2.50),
}
# Reasoning as low as each model allows ("none" is served as the lowest effort on GLM); a reply
# cap stops a runaway turn, as for the Workers AI reasoning models.
PPLX_REQUEST_OPTIONS: dict[str, dict] = {
    # without it Haiku spends its whole 16-token reply on reasoning and answers "" (1 Dec smoke
    # test); with "none" it answers the name with 0 reasoning tokens
    "anthropic/claude-haiku-5-5": {"reasoning_effort": "none"},
    "perplexity/glm-5.3-flash": {"reasoning_effort": "none"},
    # never put temperature here: options override the run's --temperature (pilot, 1 Dec)
    "openai/gpt-6-luna": {"reasoning_effort": "none"},
    "anthropic/claude-sonnet-5-5": {"reasoning_effort": "none"},
    "google/gemini-3.5-flash-lite": {},
}
PPLX_MAX_TOKENS: dict[str, int] = {
    "perplexity/glm-5.3-flash": 400,
    "anthropic/claude-sonnet-5-5": 32,
}
# Pilots of other catalog models without editing this file: PPLX_EXTRA is JSON
# {"<model>": {"price": [usd_in, usd_out], "options": {...}, "max_tokens": n}}.
for _m, _v in json.loads(os.environ.get("PPLX_EXTRA") or "{}").items():
    PPLX_PRICES[_m] = (float(_v["price"][0]), float(_v["price"][0]), float(_v["price"][1]))
    PPLX_REQUEST_OPTIONS[_m] = dict(_v.get("options") or {})
    if _v.get("max_tokens"):
        PPLX_MAX_TOKENS[_m] = int(_v["max_tokens"])


def pplx_token() -> str:
    """The API key from PERPLEXITY_API_KEY or the file ~/.pplx_key; never printed or logged."""
    tok = os.environ.get("PERPLEXITY_API_KEY")
    if tok:
        return tok.strip()
    return (Path.home() / ".pplx_key").read_text().strip()


class PerplexityClient(CloudflareClient):
    """Perplexity's Orchestrator chat endpoint with the Workers AI client's rate gate, ledger
    (``neurons`` stays 0), spend cap and deadline. 429 answers carry Retry-After, unbilled."""

    PROVIDER = "perplexity"
    PRICES = PPLX_PRICES
    OPTIONS = PPLX_REQUEST_OPTIONS
    MAX_TOKENS = PPLX_MAX_TOKENS
    BASE_URL = "https://api.perplexity.ai/orchestrator/v1"

    def __init__(self, model: str, temperature: float | None = None, **kw) -> None:
        kw.setdefault("deadline_utc", os.environ.get("PPLX_DEADLINE", "2026-12-07T00:00:00+00:00"))
        super().__init__(model, temperature, **kw)

    def _url(self) -> str:
        return PPLX_URL

    @staticmethod
    def _token() -> str:
        return pplx_token()


def make_client(
    spec: str,
    temperature: float | None = None,
    max_tokens: int = 16,
    token_param: str = "max_tokens",
    cf_options: dict | None = None,
) -> LLMClient:
    """``stub``, ``anthropic:<model>`` or ``openai:<model>``. No default model is hard-coded.
    ``token_param`` only applies to OpenAI (``max_tokens`` or ``max_completion_tokens``)."""
    if spec == "stub":
        return StubClient()
    provider, _, model = spec.partition(":")
    if provider == "anthropic" and model:
        return AnthropicClient(model, temperature, max_tokens=max_tokens)
    if provider == "openai" and model:
        return OpenAIClient(model, temperature, max_tokens=max_tokens, token_param=token_param)
    if provider == "cloudflare" and model:
        return CloudflareClient(model, temperature, max_tokens=max_tokens, **(cf_options or {}))
    if provider == "perplexity" and model:
        return PerplexityClient(model, temperature, max_tokens=max_tokens, **(cf_options or {}))
    if provider == "claude-cli" and model:
        if temperature is not None:
            raise ValueError("the claude CLI has no temperature flag; omit --temperature")
        return ClaudeCLIClient(model)
    raise ValueError(
        "client must be 'stub', 'anthropic:<model>', 'openai:<model>' or 'claude-cli:<model>'"
    )


class BudgetExceeded(RuntimeError):
    """The call or cost cap was reached; no further call is made."""


class CallBudget:
    """Thread-safe cap on the number of calls and on the cost computed from owner-given prices.

    ``check()`` runs before every call and reserves it; ``charge(usage)`` runs after it with the
    token counts the API reported. Prices are USD per million tokens and are supplied by the
    owner: none is built in. With several worker threads, calls already in flight when the cost
    cap is crossed still finish, so the cost can exceed the cap by at most ``workers`` calls.
    Retries inside one HTTP request (429, timeouts; up to 4 attempts) are not counted as calls,
    and a timed-out request may be billed without a usage report, so the caps are estimates, not
    hard limits.
    """

    def __init__(
        self,
        max_calls: int | None = None,
        max_cost_usd: float | None = None,
        price_in: float | None = None,
        price_out: float | None = None,
    ) -> None:
        if max_cost_usd is not None and (price_in is None or price_out is None):
            raise ValueError("a cost cap needs both prices (USD per million tokens)")
        self.max_calls = max_calls
        self.max_cost_usd = max_cost_usd
        self.price_in = price_in
        self.price_out = price_out
        self.calls = 0
        self.tokens_in = 0
        self.tokens_out = 0
        self._lock = threading.Lock()

    @property
    def cost_usd(self) -> float | None:
        if self.price_in is None or self.price_out is None:
            return None
        return (self.tokens_in * self.price_in + self.tokens_out * self.price_out) / 1e6

    def preload(self, calls: int, tokens_in: int, tokens_out: int) -> None:
        """Count spend of an earlier invocation (a resumed run), so the cap covers the whole run."""
        with self._lock:
            self.calls += calls
            self.tokens_in += tokens_in
            self.tokens_out += tokens_out

    def check(self) -> None:
        with self._lock:
            if self.max_calls is not None and self.calls >= self.max_calls:
                raise BudgetExceeded(f"call cap reached ({self.max_calls} calls)")
            cost = self.cost_usd
            if self.max_cost_usd is not None and cost is not None and cost >= self.max_cost_usd:
                raise BudgetExceeded(f"cost cap reached ({cost:.4f} of {self.max_cost_usd} USD)")
            self.calls += 1

    def charge(self, usage: dict, strict: bool = True) -> None:
        with self._lock:
            if self.max_cost_usd is not None and strict and not usage:
                raise BudgetExceeded(
                    "the reply reported no token usage, so the cost cap cannot hold"
                )
            self.tokens_in += int(usage.get("input_tokens", 0))
            self.tokens_out += int(usage.get("output_tokens", 0))


class BudgetedClient:
    """Wraps any client with a :class:`CallBudget`; forwards ``name`` and ``is_stub``."""

    def __init__(self, client: LLMClient, budget: CallBudget) -> None:
        self.client = client
        self.budget = budget
        self.name = client.name
        self.is_stub = client.is_stub

    def complete(self, system: str, user: str) -> str:
        self.budget.check()
        inner = getattr(self.client, "complete_with_usage", None)
        if inner is None:
            text, usage = self.client.complete(system, user), {}
        else:
            text, usage = inner(system, user)
        self.budget.charge(usage, strict=not self.is_stub)
        return text


NAME_RE = re.compile(r"[a-z]+")


def parse_name(text: str) -> str | None:
    """The single lowercase name in a reply, or None if the reply is not exactly one word."""
    words = NAME_RE.findall(text.lower())
    return words[0] if len(words) == 1 else None


def memory_prompt(memory: Sequence[str], m: int, ordered: bool = True) -> str:
    """The game prompt (``ordered=True``: the list is newest first, as in the game) or the probe
    prompt (``ordered=False``: the probe shuffles the memory, so no order is claimed)."""
    line = MEMORY_LINE if ordered else MEMORY_LINE_UNORDERED
    return f"{line}{', '.join(memory)}\n(You remember at most your last {m} encounters.)\n{ASK}"


def history_prompt(history: Sequence[tuple[str, str]], m: int) -> str:
    lines = [HISTORY_HEADER]
    for i, (own, heard) in enumerate(history[:m], start=1):
        lines.append(f"{i}. you: {own} / partner: {heard}")
    return "\n".join(lines) + f"\n{ASK}"


@dataclass
class CallStats:
    calls: int = 0
    retries: int = 0
    fallbacks: int = 0
    off_set: int = 0  # neutral-name runs: replies that are not one of the game's tokens
    real_names: int = 0  # neutral-name runs: replies that are an original (real) name of the game
    log: list[dict] = field(default_factory=list)
    _lock: threading.Lock = field(default_factory=threading.Lock, repr=False, compare=False)

    def add(
        self, calls: int = 0, retries: int = 0, fallbacks: int = 0, off_set: int = 0,
        real_names: int = 0,
    ) -> None:  # fmt: skip
        """Thread-safe increment (the simulation may call the client from several threads)."""
        with self._lock:
            self.calls += calls
            self.retries += retries
            self.fallbacks += fallbacks
            self.off_set += off_set
            self.real_names += real_names


class LLMAgent(Agent):
    """A player whose choice is made by a language model.

    ``mode="memory"``: the model sees exactly the memory the rule-based agents use (the modal
    FIFO queue), so any difference in behaviour comes from the choice rule alone.
    ``mode="history"``: the model sees its last rounds as "you / partner" pairs and does its own
    bookkeeping; the modal memory is still kept for analysis.
    If a reply is not a single word the agent asks once more, then falls back to its newest
    remembered name; the counts are kept in ``stats`` and must be reported with any result.
    """

    kind = "llm"

    def __init__(
        self,
        m: int,
        client: LLMClient,
        mode: str = "memory",
        stats: CallStats | None = None,
        keep_log: bool = False,
        variant=None,
        token_set: frozenset[str] | None = None,
        originals: frozenset[str] | None = None,
    ) -> None:
        super().__init__(m)
        if mode not in ("memory", "history"):
            raise ValueError("mode must be 'memory' or 'history'")
        # ``variant``: a namegame.variants.PromptVariant (None = the prompts of the main runs).
        # ``token_set``/``originals``: neutral-name runs; replies are checked against the game's
        # pseudo-word tokens and counted when they are not one (``off_set``) or are a real name.
        self.variant = variant
        self.token_set = token_set
        self.originals = originals or frozenset()
        self.client = client
        self.mode = mode
        self.stats = stats if stats is not None else CallStats()
        self.keep_log = keep_log
        self.history: list[tuple[str, str]] = []
        self.ordered = True  # False in the probe, whose memories are shuffled

    def build_prompt(self) -> str:
        v = self.variant
        if self.mode == "history" and self.history:
            return (
                v.history_prompt(self.history, self.m)
                if v
                else history_prompt(self.history, self.m)
            )
        return (
            v.memory_prompt(self.memory, self.m)
            if v
            else memory_prompt(self.memory, self.m, self.ordered)
        )

    def choose(self, rng: random.Random) -> str:  # noqa: ARG002
        prompt = self.build_prompt()
        system = self.variant.system if self.variant else SYSTEM_PROMPT
        name = None
        reply = ""
        for attempt in range(2):
            self.stats.add(calls=1)
            text = prompt if attempt == 0 else prompt + "\nReply with exactly one name."
            try:
                reply = self.client.complete(system, text)
            except BudgetExceeded:
                self.stats.add(calls=-1)  # the budget refused this call: it was never made
                raise
            name = parse_name(reply)
            if name is not None:
                break
            self.stats.add(retries=1)
        fell_back = name is None
        if fell_back:
            self.stats.add(fallbacks=1)
            name = self.memory[0]
        elif self.token_set is not None and name not in self.token_set:
            self.stats.add(off_set=1, real_names=int(name in self.originals))
        if self.keep_log:
            self.stats.log.append(
                {"prompt": prompt, "reply": reply, "name": name, "fallback": fell_back}
            )
        return name

    def update(self, own: str, heard: str) -> None:
        super().update(own, heard)
        self.history.insert(0, (own, heard))
        del self.history[self.m :]


def llm_factory(client: LLMClient, m: int, mode: str, stats: CallStats, keep_log: bool = False):
    """Agent factory for :func:`namegame.sim.run_emergence` (all agents share ``stats``)."""

    def make(_index: int, _rng: random.Random) -> Agent:
        return LLMAgent(m, client, mode, stats, keep_log)

    return make


# --------------------------------------------------------------------------------------------
# Memory probe: show the model memories with k slots of one name and m-k of another.
# --------------------------------------------------------------------------------------------

PROBE_NAMES = ("maria", "david")


def probe_memory(k: int, m: int, rng: random.Random) -> tuple[list[str], str]:
    """A random-order memory with ``k`` slots of the target name and ``m-k`` of the other.
    The target/other assignment is randomised so that name priors cancel out."""
    a, b = rng.sample(PROBE_NAMES, 2)
    mem = [a] * k + [b] * (m - k)
    rng.shuffle(mem)
    return mem, a


def run_probe(
    client: LLMClient,
    m: int = 12,
    reps: int = 20,
    seed: int = 0,
    mode: str = "memory",
    stats: CallStats | None = None,
    skip: set[tuple[int, int]] | None = None,
    on_row: Callable[[dict], None] | None = None,
) -> tuple[list[dict], CallStats]:
    """Ask ``reps`` times for each k = 0..m how often the model writes the name that fills k
    slots. Returns one row per call made. In ``history`` mode the memory is shown as rounds in
    which the player met that name in the matching slots (partner column), own column repeated.

    ``skip`` holds (k, rep) units that an earlier run finished (resume): their memories are still
    drawn so the random stream, and therefore every later memory, is the same as in an
    uninterrupted run, but the model is not asked. ``on_row`` is called after every finished row
    (the CLI writes its checkpoint there)."""
    rng = random.Random(f"probe|{seed}|{m}")
    stats = stats if stats is not None else CallStats()
    skip = skip or set()
    rows = []
    for k in range(m + 1):
        for rep in range(reps):
            mem, target = probe_memory(k, m, rng)
            if (k, rep) in skip:
                continue
            agent = LLMAgent(m, client, mode, stats)
            agent.ordered = False
            agent.memory[:] = mem
            if mode == "history":
                agent.history = [(x, x) for x in mem]
            name = agent.choose(rng)
            row = {
                "k_target": k,
                "m": m,
                "rep": rep,
                "target": target,
                "answer": name,
                "chose_target": int(name == target),
                "client": client.name,
                "is_stub": int(client.is_stub),
                "mode": mode,
            }
            rows.append(row)
            if on_row is not None:
                on_row(row)
    return rows, stats
