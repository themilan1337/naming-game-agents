"""Robustness block (prompt paraphrase, neutral names, temperature): offline tests, no network.

Written before the code. Covers the name mapping (round trip, consistency inside a game, no
collision with a real name of the data), the prompt variants (selection, same information, no
forbidden words), the temperature plumbing and the refusal of Workers AI.
"""

import importlib.util
import json
import os
import re
import subprocess
from pathlib import Path

import pytest

from namegame import empirical as emp
from namegame import llm
from namegame.llm import (
    SYSTEM_PROMPT,
    CallStats,
    LLMAgent,
    PerplexityClient,
    StubClient,
    history_prompt,
    make_client,
    memory_prompt,
)
from namegame.pseudonames import NameMap, reserved_words
from namegame.variants import VARIANTS, select_variant

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data/cache/ref/NameGame-2015-2018-all.tsv"
needs_data = pytest.mark.skipif(not DATA.exists(), reason="recorded games not fetched")
FORBIDDEN = ["naming game", "convention", "centola", "baronchelli", "guilbeault", "caplan", "pnas"]


def load_script(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def real_names() -> set[str]:
    out = set()
    for rows in emp.load_interactions(DATA).values():
        for r in rows:
            out |= {r.a_name, r.b_name}
    return out


# ---------------------------------------------------------------- name mapping


NAMES = ["sarah", "emma", "david", "na", "lisa", "john"]


def test_name_map_round_trip_and_injective():
    nm = NameMap("g1", NAMES, reserved_words(NAMES))
    assert len(set(nm.forward.values())) == len(NAMES)
    for n in NAMES:
        assert nm.back[nm(n)] == n
    assert nm.tokens == frozenset(nm.forward.values())
    assert nm.originals == frozenset(NAMES)
    assert nm("someone-new") == "someone-new"  # a name outside the map passes through


def test_name_map_is_consistent_inside_a_game_and_differs_between_games():
    a1 = NameMap("g1", NAMES, reserved_words(NAMES))
    a2 = NameMap("g1", list(reversed(NAMES)), reserved_words(NAMES))
    b = NameMap("g2", NAMES, reserved_words(NAMES))
    assert a1.forward == a2.forward  # same key and names: the same tokens, whatever the order
    assert a1.forward != b.forward  # another game gets other tokens
    pairs = [("sarah", "emma"), ("emma", "sarah")]
    mapped = a1.pairs(pairs)
    assert mapped == [(a1("sarah"), a1("emma")), (a1("emma"), a1("sarah"))]
    assert mapped[0][0] == mapped[1][1] and mapped[0][1] == mapped[1][0]


def test_tokens_look_like_pseudo_words():
    nm = NameMap("g3", [f"n{i}" for i in range(200)])
    for t in nm.tokens:
        assert re.fullmatch(r"[a-z]{4,5}", t), t
        assert re.search(r"[aeiou]", t) and re.match(r"[^aeiou]", t)


def test_tokens_avoid_reserved_words_and_the_dictionary():
    reserved = {"banot", "kilem"}
    nm = NameMap("g4", [f"n{i}" for i in range(300)], reserved)
    assert not (nm.tokens & reserved)
    dic = Path("/usr/share/dict/words")
    if dic.exists():
        nm = NameMap("g5", [f"n{i}" for i in range(300)], reserved_words(reserved))
        words = {w.strip().lower() for w in dic.read_text(errors="ignore").splitlines()}
        assert reserved_words(reserved) >= {w for w in words if 3 <= len(w) <= 6 and w.isalpha()}
        assert not (nm.tokens & words)


@needs_data
def test_no_token_equals_a_real_name_of_the_data():
    real = real_names()
    reserved = reserved_words(real)
    assert "emma" in real and len(real) > 500
    for g in range(60):
        nm = NameMap(f"2015|24|{g}", sorted(real)[:400], reserved)
        assert not (nm.tokens & real)
        assert nm.originals <= real


def test_empty_and_unknown_inputs():
    nm = NameMap("g", [])
    assert nm.tokens == frozenset() and nm.history([("a", "b")]) == [("a", "b")]
    with pytest.raises(ValueError):
        NameMap("g", ["a", "b"], reserved={"x"}, max_tries=0)


# ---------------------------------------------------------------- prompt variants


def test_select_variant():
    assert select_variant("base") is VARIANTS["base"]
    assert select_variant("paraphrase") is VARIANTS["paraphrase"]
    assert select_variant(None) is VARIANTS["base"]
    with pytest.raises(ValueError):
        select_variant("nonsense")


def test_base_variant_is_byte_identical_to_the_main_runs():
    b = VARIANTS["base"]
    mem = ["sarah", "emma", "sarah"]
    assert b.system == SYSTEM_PROMPT
    assert b.memory_prompt(mem, 12) == memory_prompt(mem, 12)
    hist = [("sarah", "emma"), ("emma", "emma")]
    assert b.history_prompt(hist, 12) == history_prompt(hist, 12)


def test_paraphrase_differs_in_wording_and_order_but_carries_the_same_information():
    b, p = VARIANTS["base"], VARIANTS["paraphrase"]
    mem = ["sarah", "emma", "sarah", "lisa"]
    hist = [("sarah", "emma"), ("emma", "emma"), ("lisa", "sarah")]
    assert p.system != b.system
    assert p.memory_prompt(mem, 12) != b.memory_prompt(mem, 12)
    assert p.history_prompt(hist, 12) != b.history_prompt(hist, 12)
    # the same names, in the same order, and the same memory size
    assert p.parse_names(p.memory_prompt(mem, 12)) == mem
    assert p.parse_names(p.history_prompt(hist, 12)) == [x for pair in hist for x in pair]
    assert "12" in p.memory_prompt(mem, 12) and "12" in b.memory_prompt(mem, 12)
    # another order of instructions: the question is first in the paraphrase, last in the base
    assert b.memory_prompt(mem, 12).rstrip().endswith("?")
    assert p.memory_prompt(mem, 12).splitlines()[0].endswith("?")
    assert p.history_prompt(hist, 12).splitlines()[0].endswith("?")
    # the output format instruction is kept: one first name, lowercase, nothing else
    low = p.system.lower()
    assert "single first name" in low and "lowercase" in low
    # history keeps only the m newest rounds, as in the base
    long = [("a", "b")] * 20
    assert p.history_prompt(long, 12).count("\n") == p.history_prompt(long[:12], 12).count("\n")


@pytest.mark.parametrize("key", ["paraphrase", "base"])
def test_prompts_of_the_new_variant_name_no_game_paper_or_authors(key):
    v = VARIANTS[key]
    text = " ".join(
        [v.system, v.memory_prompt(["sarah", "emma"], 12), v.history_prompt([("a", "b")], 12)]
    ).lower()
    hits = [w for w in FORBIDDEN if w in text]
    if key == "paraphrase":
        assert hits == []
    else:  # documented finding of 3 Dec 2026: the main prompt says "naming game" in sentence one
        assert hits == ["naming game"]


def test_paraphrase_label_differs_from_paraphrase_only_by_the_label_sentence():
    p, pl = VARIANTS["paraphrase"], VARIANTS["paraphrase-label"]
    assert select_variant("paraphrase-label") is pl
    # system prompt: byte-level, the label sentence in front and nothing else
    label = "You are one player in a naming game. "
    assert SYSTEM_PROMPT.startswith(label)  # the label sentence is the base's first sentence
    assert pl.system == label + p.system
    assert pl.system.replace(label, "", 1) == p.system
    # everything else (user prompts, parsers) is the paraphrase's, byte for byte
    mem = ["sarah", "emma", "sarah", "lisa"]
    hist = [("sarah", "emma"), ("emma", "emma"), ("lisa", "sarah")]
    assert pl.memory_prompt(mem, 12) == p.memory_prompt(mem, 12)
    assert pl.history_prompt(hist, 12) == p.history_prompt(hist, 12)
    assert (pl.memory_tpl, pl.history_tpl, pl.history_line) == (
        p.memory_tpl, p.history_tpl, p.history_line,
    )  # fmt: skip
    assert pl.parse_names(pl.memory_prompt(mem, 12)) == mem
    # the label is the only forbidden word, and only in the system prompt
    text = " ".join([pl.system, pl.memory_prompt(mem, 12), pl.history_prompt(hist, 12)]).lower()
    assert [w for w in FORBIDDEN if w in text] == ["naming game"]
    assert "naming game" not in " ".join([pl.memory_prompt(mem, 12), pl.history_prompt(hist, 12)])


def test_llm_agent_uses_the_variant_system_prompt_and_templates():
    seen = []

    class Rec(StubClient):
        def complete(self, system, user):
            seen.append((system, user))
            return "emma"

    p = VARIANTS["paraphrase"]
    for mode in ("memory", "history"):
        a = LLMAgent(12, Rec(), mode, CallStats(), variant=p)
        a.update("sarah", "emma")
        a.memory, a.history = ["sarah", "emma"], [("sarah", "emma")]
        assert a.choose(None) == "emma"
        assert seen[-1][0] == p.system
    assert seen[0][1] == p.memory_prompt(["sarah", "emma"], 12)
    assert seen[1][1] == p.history_prompt([("sarah", "emma")], 12)
    d = LLMAgent(12, Rec(), "memory", CallStats())  # no variant: the main prompt, unchanged
    d.memory = ["sarah"]
    d.choose(None)
    assert seen[-1] == (SYSTEM_PROMPT, memory_prompt(["sarah"], 12))


def test_agent_counts_replies_outside_the_token_set_and_real_names():
    nm = NameMap("g", ["sarah", "emma"], reserved_words(["sarah", "emma"]))
    t_sarah = nm("sarah")
    replies = iter([t_sarah, "sarah", "zorbix"])

    class Rec(StubClient):
        def complete(self, system, user):
            return next(replies)

    stats = CallStats()
    a = LLMAgent(12, Rec(), "memory", stats, token_set=nm.tokens, originals=nm.originals)
    a.memory = [t_sarah]
    assert [a.choose(None) for _ in range(3)] == [t_sarah, "sarah", "zorbix"]
    assert stats.off_set == 2 and stats.real_names == 1


# ---------------------------------------------------------------- temperature plumbing


@pytest.mark.parametrize("t", [0.0, 0.5, 1.0])
def test_perplexity_request_carries_the_run_temperature(monkeypatch, t):
    monkeypatch.setenv("PERPLEXITY_API_KEY", "x")
    c = make_client("perplexity:openai/gpt-6-luna", t, 16, "max_tokens", {})
    assert isinstance(c, PerplexityClient)
    _, _, payload = c.request("s", "u")
    assert payload["temperature"] == t
    assert payload["reasoning_effort"] == "none" and payload["max_tokens"] == 16
    assert payload["model"] == "openai/gpt-6-luna"


def test_raw_chat_temperature_override_keeps_zero(monkeypatch):
    monkeypatch.setenv("PERPLEXITY_API_KEY", "x")
    c = make_client("perplexity:openai/gpt-6-luna", 1.0, 16, "max_tokens", {})
    got = {}

    def fake_post(url, headers, payload):
        got.update(payload)
        return {"choices": [{"message": {"content": "emma"}}], "usage": {}}

    monkeypatch.setattr(c, "_post", fake_post)
    c.raw_chat("s", "u", max_tokens=16, temperature=0)
    assert got["temperature"] == 0


def test_workers_ai_is_refused_when_the_guard_is_set(monkeypatch):
    monkeypatch.setenv("CF_API_TOKEN", "x")
    monkeypatch.setenv("NO_WORKERS_AI", "1")
    with pytest.raises(RuntimeError, match="Workers AI"):
        make_client("cloudflare:@cf/meta/llama-3.3-70b-instruct-fp8-fast")
    monkeypatch.setenv("PERPLEXITY_API_KEY", "x")  # Perplexity is not affected
    assert make_client("perplexity:openai/gpt-6-luna").name == "perplexity:openai/gpt-6-luna"
    assert llm.CloudflareClient.PROVIDER == "cloudflare"


# ---------------------------------------------------------------- seeded_runs plumbing

sr = load_script("seeded_runs")
sr._BANKS["2015"] = {"CB2015-1": [[("anna", "anna")] * 12] * 30}
sr._BANKS["2018"] = {"CBBB2018-1": [[("anna", "anna")] * 12] * 30}


def run_main(monkeypatch, tmp_path, *argv):
    seen = {}
    real = StubClient()

    def fake_make_client(spec, temperature, *a, **k):
        seen.update(spec=spec, temperature=temperature)
        real.options, real.max_tokens, real.rate_limited = {}, 16, 0
        real.flush = lambda: None
        return real

    monkeypatch.setattr(sr, "make_client", fake_make_client)
    monkeypatch.setattr("sys.argv", ["seeded_runs.py", *argv])
    sr.main()
    return seen


def test_temperature_reaches_the_client_label_and_rows(monkeypatch, tmp_path):
    for t in ("0", "0.5"):
        out = tmp_path / f"conv_{t}.jsonl"
        seen = run_main(
            monkeypatch, tmp_path, "convergence", "--client", "perplexity:openai/gpt-6-luna",
            "--label", "gpt-6-luna-temp", "--mode", "memory", "--temperature", t,
            "--sets", "2015", "--n", "24", "--games", "2", "--ledger", str(tmp_path / "l.csv"),
            "--out", str(out),
        )  # fmt: skip
        assert seen["temperature"] == float(t)
        recs = [json.loads(line) for line in out.read_text().splitlines()]
        assert sorted(r["unit"] for r in recs) == [
            f"gpt-6-luna-temp-memory-T{float(t):g}|2015|24|{g}" for g in range(2)
        ]
        assert all(r["rows"][0]["temperature"] == float(t) for r in recs)
        assert json.loads(Path(f"{out}.meta.json").read_text())["temperature"] == float(t)


def test_variant_and_neutral_names_are_recorded_and_applied(monkeypatch, tmp_path):
    out = tmp_path / "cm.jsonl"
    run_main(
        monkeypatch, tmp_path, "critmass", "--client", "perplexity:openai/gpt-6-luna",
        "--label", "gpt-6-luna-names", "--mode", "history", "--variant", "paraphrase",
        "--names", "neutral", "--rng-name", "gpt-6-luna", "--sets", "2018", "--learners", "18",
        "--k", "0", "12", "--games", "1", "--post-rounds", "3", "--ledger",
        str(tmp_path / "l.csv"), "--out", str(out),
    )  # fmt: skip
    rec = json.loads(out.read_text().splitlines()[0])
    rows = rec["rows"]
    assert {r["variant"] for r in rows} == {"paraphrase"} and {r["names"] for r in rows} == {
        "neutral"
    }
    assert all(r["agent"] == "gpt-6-luna-names" for r in rows)
    assert rows[0]["old_name"] != "anna" and re.fullmatch(r"[a-z]{4,5}", rows[0]["old_name"])
    assert rows[0]["new_name"] != rows[0]["old_name"]
    assert re.fullmatch(r"[a-z]{4,5}", rows[0]["new_name"])


def test_rng_name_pairs_games_with_the_main_run(monkeypatch, tmp_path):
    """Same seeds and the same pairing stream as the main label, whatever the run label."""
    t_main = {"agent": "gpt-6-luna", "set": "2015", "n": 24, "game": 3, "max_rounds": 4}
    t_var = {**t_main, "agent": "gpt-6-luna-x", "rng_agent": "gpt-6-luna"}
    who = (StubClient(), "memory", CallStats(), {})
    a = sr.convergence_unit(t_main, who)
    b = sr.convergence_unit(t_var, who)
    assert a["top_share_by_round"] == b["top_share_by_round"] and a["seed_games"] == b["seed_games"]
    assert b["agent"] == "gpt-6-luna-x"


# ---------------------------------------------------------------- replay sample


def test_replay_sample_is_fixed_and_from_round_13_with_a_threshold_prediction():
    rp = load_script("robustness_replay")
    rows = [{"round": str(r), "threshold_pred": "x" if r % 3 else ""} for r in range(1, 60)] * 40
    s1 = rp.sample_indices(rows, 100)
    s2 = rp.sample_indices(rows, 100)
    assert s1 == s2 and len(s1) == 100 == len(set(s1)) and s1 == sorted(s1)
    assert all(int(rows[i]["round"]) >= 13 and rows[i]["threshold_pred"] for i in s1)
    assert len(rp.sample_indices(rows[:30], 100)) == sum(
        int(r["round"]) >= 13 and bool(r["threshold_pred"]) for r in rows[:30]
    )


# ---------------------------------------------------------------- launcher


def launcher(*argv):
    env = {**os.environ, "DRY": "1", "CF_API_TOKEN": "leak", "CLOUDFLARE_API_TOKEN": "leak"}
    p = subprocess.run(
        ["bash", str(ROOT / "scripts/robustness_plan.sh"), *argv],
        capture_output=True, text=True, env=env, cwd=ROOT,
    )  # fmt: skip
    return p


@pytest.mark.parametrize(
    "variant,mode,extra",
    [
        ("paraphrase", "memory", "--variant paraphrase"),
        ("paraphrase", "history", "--variant paraphrase"),
        ("names", "memory", "--names neutral"),
        ("paraphrase-label", "memory", "--variant paraphrase-label"),
        ("paraphrase-label", "history", "--variant paraphrase-label"),
        ("temp0", "history", "--temperature 0"),
        ("temp0.5", "memory", "--temperature 0.5"),
    ],
)
def test_launcher_builds_perplexity_only_commands(variant, mode, extra):
    p = launcher(variant, mode)
    assert p.returncode == 0, p.stderr
    out = p.stdout
    assert extra in out and f"--mode {mode}" in out
    assert "perplexity:openai/gpt-6-luna" in out and "cloudflare" not in out.lower()
    assert f"gpt-6-luna-{variant}" in out and "--rng-name gpt-6-luna" in out
    assert "results/robustness/" in out and "--ledger results/robustness/ledger_" in out
    assert "--k 0 2 3 4 5 6 7 8 10 12" in out and "--games 8" in out and "--games 12" in out
    assert "CF_API_TOKEN" not in out  # the Workers AI variables are removed from the environment


def test_launcher_replay_steps():
    assert "robustness_replay.py" in launcher("paraphrase", "memory").stdout
    assert "robustness_replay.py" not in launcher("temp0.5", "memory").stdout
    assert "robustness_replay.py" not in launcher("paraphrase-label", "history").stdout
    assert launcher("bogus", "memory").returncode != 0


def test_plan_launcher_temperature_path_is_wired():
    plan = (ROOT / "scripts/pplx_plan.sh").read_text()
    run = (ROOT / "scripts/run_model_plan.sh").read_text()
    assert "--temperature" in plan and "TEMP" in plan
    assert "${TEMP:-1.0}" in run and "--temperature 1.0" not in run
    for f in ("pplx_plan.sh", "run_model_plan.sh", "robustness_plan.sh"):
        assert subprocess.run(["bash", "-n", str(ROOT / "scripts" / f)]).returncode == 0
