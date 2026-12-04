"""Replay the recorded human choices at temperature 0 and measure the probability of every name.

For every recorded human choice (23,852, 21 games) the model sees the memory that player held
(``--mode memory``) or the last rounds as "you / partner" pairs (``--mode history``), exactly as in
``llm_replay.py``, and answers at temperature 0 with the log-probabilities of the best 20 tokens.
For the rows where the top name fills 5, 6 or 7 of the 12 slots (the rows where the rules differ)
the probability of every name in the player's memory (and every name shown in the prompt, and the
written name) is computed as the probability that the whole answer is that name
(``namegame.nameprobs``: a search over text prefixes, one extra call per prefix).
Models that return no logprobs (Qwen2.5 Coder 32B) get ``--mc K``: K replies at temperature 1 on the
same rows, and the share of replies per name is the estimate.

Resumable: every answered call is appended at once to a jsonl file next to the output. Output
(``--out-dir``): ``<label>-<mode>.rows.csv``, ``.json`` (settings, counts, spend), and the jsonl
caches. Spend goes to the ledger under the label ``yang3-<label>-<mode>-t0`` and the run stops at
``--spend-cap`` (USD of list price for all rows whose label starts with ``yang3-``) or at the
deadline.

  uv run python scripts/replay_t0_probs.py --label llama-3.3-70b --mode memory \
      --client cloudflare:@cf/meta/llama-3.3-70b-instruct-fp8-fast
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import random
import threading
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from namegame import empirical as emp
from namegame.llm import (
    SYSTEM_PROMPT,
    BudgetExceeded,
    LLMAgent,
    make_client,
    parse_name,
    parse_prompt_names,
)
from namegame.nameprobs import mc_name_probs, score_names, tokens_from_choice

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data/cache/ref/NameGame-2015-2018-all.tsv"
KINDS = ("threshold", "imitate", "optimize", "optimize_recent_tie")
LEDGER_PREFIX = "yang3-"


def key_of(prompt: str) -> str:
    return hashlib.sha1(prompt.encode()).hexdigest()[:16]


def top_count(memory) -> int:
    return Counter(memory).most_common(1)[0][1] if memory else 0


def load_jsonl(path: Path, key) -> dict:
    out = {}
    if path.exists():
        for line in path.read_text().splitlines():
            try:
                r = json.loads(line)
            except json.JSONDecodeError:  # a torn last line
                continue
            out[key(r)] = r
    return out


class Jsonl:
    def __init__(self, path: Path) -> None:
        self.path, self.lock = path, threading.Lock()

    def add(self, rec: dict) -> None:
        with self.lock, self.path.open("a") as f:
            f.write(json.dumps(rec, separators=(",", ":")) + "\n")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--client", required=True)
    ap.add_argument("--label", required=True)
    ap.add_argument("--mode", choices=["memory", "history"], default="memory")
    ap.add_argument("--mc", type=int, default=0, help="K samples at T=1 instead of logprobs")
    ap.add_argument("--workers", type=int, default=48)
    ap.add_argument("--rpm", type=int, default=900)
    ap.add_argument("--spend-cap", type=float, default=600.0)
    ap.add_argument("--ledger", default=str(ROOT / "results/cf_ledger.csv"))
    ap.add_argument("--out-dir", default=str(ROOT / "results/three_experiments/replay_t0"))
    ap.add_argument("--limit", type=int, default=0, help="first N observations only (smoke test)")
    ap.add_argument("--repeat-check", type=int, default=300)
    ap.add_argument("--min-mass", type=float, default=1e-5)
    ap.add_argument(
        "--max-roots",
        type=int,
        default=0,
        help="answer at most this many distinct prompts (random part; 0 = all)",
    )
    ap.add_argument("--no-logprobs", action="store_true", help="roots without log-probabilities")
    ap.add_argument("--m", type=int, default=12, help="memory size shown to the model")
    ap.add_argument("--root-only", action="store_true", help="temperature-0 answers only")
    ap.add_argument(
        "--focus", choices=["mid", "early"], default="mid",
        help="rows with name probabilities: top name in 5 to 7 slots (mid) or rounds 2-12",
    )  # fmt: skip
    a = ap.parse_args()

    obs = emp.replay(emp.load_interactions(DATA), a.m, KINDS)
    if a.limit:
        random.Random("t0-limit").shuffle(obs)
        obs = obs[: a.limit]
    full = f"{a.label}-{a.mode}" + (f"-M{a.m}" if a.m != 12 else "")
    cf = {
        "ledger": Path(a.ledger),
        "label": f"{LEDGER_PREFIX}{full}-t0",
        "spend_cap": a.spend_cap,
        "rpm": a.rpm,
        "ledger_prefix": LEDGER_PREFIX,
    }
    client = make_client(a.client, 0.0, 16, "max_tokens", cf)
    use_lp = a.mc == 0 and not a.no_logprobs
    out = Path(a.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    stem = out / full
    agent = LLMAgent(a.m, None, a.mode)  # only used to build the prompt

    def prompt_of(o) -> str:
        agent.memory, agent.history = list(o.memory), list(o.history)
        return agent.build_prompt()

    prompts: dict[str, str] = {}
    focus: set[str] = set()  # keys of prompts of rows whose top name fills 5 to 7 of 12 slots
    for o in obs:
        p = prompt_of(o)
        prompts.setdefault(key_of(p), p)
        if a.root_only:
            continue
        if a.focus == "early":
            if o.round <= 12:
                focus.add(key_of(p))
        elif len(o.memory) == a.m and 5 <= top_count(o.memory) <= 7:
            focus.add(key_of(p))
    root_log = Jsonl(Path(f"{stem}.root.jsonl"))
    tree_log = Jsonl(Path(f"{stem}.tree.jsonl"))
    mc_log = Jsonl(Path(f"{stem}.mc.jsonl"))
    rep_log = Jsonl(Path(f"{stem}.repeat.jsonl"))
    roots = load_jsonl(root_log.path, lambda r: r["k"])
    tree = load_jsonl(tree_log.path, lambda r: (r["k"], r["s"]))
    mcs = load_jsonl(mc_log.path, lambda r: r["k"])
    reps = load_jsonl(rep_log.path, lambda r: r["k"])
    print(
        f"{full}: {len(obs)} observations, {len(prompts)} prompts, {len(focus)} focus prompts, "
        f"{len(roots)} roots cached",
        flush=True,
    )
    t0 = time.time()
    stopped = ""

    def run(fn, items, what: str) -> None:
        nonlocal stopped
        done = 0
        lock = threading.Lock()

        def one(x) -> None:
            nonlocal done
            fn(x)
            with lock:
                done += 1
                if done % 1000 == 0:
                    print(f"  {what}: {done}/{len(items)} in {time.time() - t0:.0f}s", flush=True)

        try:
            with ThreadPoolExecutor(a.workers) as ex:
                list(ex.map(one, items))
        except BudgetExceeded as e:
            stopped = str(e)

    # Reasoning models (gpt-oss, Inkling, GLM 5.3) spend tokens on reasoning before the name: with
    # 16 tokens every gpt-oss and Inkling root came back empty (finish "length") on 28 Nov. Use the
    # client's own limit (CF_MAX_TOKENS), which the seeded games already use; 16 for the others.
    root_tokens = max(16, int(getattr(client, "max_tokens", 16) or 16))

    def ask_root(k: str) -> None:
        d = client.raw_chat(
            SYSTEM_PROMPT,
            prompts[k],
            max_tokens=root_tokens,
            temperature=0,
            top_logprobs=20 if use_lp else 0,
        )
        ch = d["choices"][0]
        content = ch["message"].get("content") or ""
        path = ((ch.get("logprobs") or {}).get("content")) or []
        rec = {
            "k": k,
            "reply": content,
            "finish": ch.get("finish_reason"),
            "path": [[t["token"], round(t["logprob"], 6)] for t in path],
            "top0": [[t, round(p, 8)] for t, p in tokens_from_choice(ch)],
        }
        roots[k] = rec
        root_log.add(rec)

    todo = [k for k in prompts if k not in roots]
    if a.max_roots:  # rate-limited models: a uniform random part of the prompts, not the first ones
        random.Random("t0-roots").shuffle(todo)
        todo = todo[: max(0, a.max_roots - len(roots))]
    run(ask_root, todo, "root")

    obs_by_key = {}
    for o in obs:
        obs_by_key.setdefault(key_of(prompt_of(o)), o)

    def candidates(k: str) -> list[str]:
        o = obs_by_key[k]
        c = set(o.memory) | set(parse_prompt_names(prompts[k]))
        w = parse_name(roots[k]["reply"])
        if w:
            c.add(w)
        return sorted(x for x in c if x.isalpha() and x.isascii() and x.islower())

    def ask_tree(k: str) -> None:
        r = roots[k]
        root = [(t, p) for t, p in r["top0"]]

        def fetch(prefix: str):
            if prefix == "":
                return root
            hit = tree.get((k, prefix))
            if hit is None:
                d = client.raw_chat(
                    SYSTEM_PROMPT, prompts[k], prefill=prefix, max_tokens=1, temperature=0,
                    top_logprobs=20,
                )  # fmt: skip
                hit = {
                    "k": k,
                    "s": prefix,
                    "d": [[t, round(p, 8)] for t, p in tokens_from_choice(d["choices"][0])],
                }
                tree[(k, prefix)] = hit
                tree_log.add(hit)
            return [(t, p) for t, p in hit["d"]]

        res = score_names(fetch, candidates(k), a.min_mass)
        r["_probs"] = res

    def ask_mc(k: str) -> None:
        reps_ = []
        for j in range(a.mc):
            seed = int(hashlib.sha1(f"{k}|{j}".encode()).hexdigest()[:8], 16)
            d = client.raw_chat(
                SYSTEM_PROMPT, prompts[k], max_tokens=16, temperature=1.0, seed=seed
            )
            reps_.append(d["choices"][0]["message"].get("content") or "")
        rec = {"k": k, "replies": reps_}
        mcs[k] = rec
        mc_log.add(rec)

    focus_keys = sorted(k for k in focus if k in roots)
    if use_lp:
        run(ask_tree, focus_keys, "tree")
    else:
        run(ask_mc, [k for k in focus_keys if k not in mcs], "mc")

    n_rep = 0 if a.root_only or a.focus == "early" else a.repeat_check
    rep_keys = sorted(prompts)[:: max(1, len(prompts) // max(1, n_rep))][:n_rep] if n_rep else []

    def ask_repeat(k: str) -> None:
        d = client.raw_chat(SYSTEM_PROMPT, prompts[k], max_tokens=16, temperature=0)
        rec = {"k": k, "reply": d["choices"][0]["message"].get("content") or ""}
        reps[k] = rec
        rep_log.add(rec)

    run(ask_repeat, [k for k in rep_keys if k not in reps and k in roots], "repeat")
    client.flush()

    rows = []
    for o in obs:
        k = key_of(prompt_of(o))
        r = roots.get(k)
        if r is None:
            continue
        name = parse_name(r["reply"])
        fb = name is None
        if fb:
            name = o.memory[0]
        cnt = Counter(o.memory)
        row = {
            "exp_id": o.exp_id, "source": o.source, "round": o.round, "observed": o.name,
            "llm": name, "llm_hit": int(name == o.name), "fallback": int(fb),
            "slots": len(o.memory), "top_count": top_count(o.memory),
            "top_name": cnt.most_common(1)[0][0] if cnt else "",
            "path_prob": "",
        }  # fmt: skip
        if r["path"]:
            row["path_prob"] = round(math.exp(sum(t[1] for t in r["path"])), 6)
        for kind in KINDS:
            row[f"{kind}_pred"] = o.predicted[kind] or ""
        res = None
        if k in focus:
            if use_lp and "_probs" in r:
                res = r["_probs"]
            elif not use_lp and k in mcs:
                res = mc_name_probs(mcs[k]["replies"], candidates(k))
        if res is not None:
            row["prob_argmax_name"] = res.argmax or ""
            row["prob_argmax"] = round(max(res.p.values()), 6) if res.p else ""
            row["prob_written"] = round(res.p.get(name, 0.0), 6)
            row["prob_top_memory_name"] = round(res.p.get(row["top_name"], 0.0), 6)
            row["prob_memory_names"] = round(sum(res.p.get(n, 0.0) for n in cnt), 6)
            row["prob_other"] = round(res.other, 6)
            row["prob_lost"] = round(res.lost, 6)
            row["prob_calls"] = res.calls
            row["probs"] = json.dumps({n: round(v, 5) for n, v in res.p.items() if v > 1e-4})
        rows.append(row)
    fields: list[str] = []
    for r in rows:
        for c in r:
            if c not in fields:
                fields.append(c)
    rows_stem = Path(f"{stem}-early" if a.focus == "early" else str(stem))
    with Path(f"{rows_stem}.rows.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields, lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
    same = [reps[k]["reply"] == roots[k]["reply"] for k in reps if k in roots]
    meta = {
        "client": client.name, "label": a.label, "mode": a.mode, "temperature": 0,
        "logprobs": use_lp, "mc_samples": a.mc, "observations": len(rows),
        "unique_prompts": len(prompts), "focus_prompts": len(focus),
        "fallbacks": sum(r["fallback"] for r in rows),
        "repeat_check": {"n": len(same), "same_reply": sum(same)},
        "wall_seconds": round(time.time() - t0, 1), "rate_limited_429": client.rate_limited,
        "stopped_reason": stopped,
    }  # fmt: skip
    meta.update(m=a.m, focus=a.focus, root_only=a.root_only)
    Path(f"{rows_stem}.json").write_text(json.dumps(meta, indent=1) + "\n")
    print(json.dumps(meta))
    if stopped:
        raise SystemExit(f"stopped: {stopped}")


if __name__ == "__main__":
    main()
