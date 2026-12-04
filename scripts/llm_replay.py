"""Replay the recorded human games through a language model (the paper's Fig. 3C comparison).

For every recorded human choice the model sees the memory that player held (``--mode memory``:
the last 12 names, newest first, the game prompt) or the player's last rounds as "you / partner"
pairs (``--mode history``), and the name it writes is compared with the name the person wrote.
Identical prompts are asked once. Rows are written one per observation, so game-level and
bootstrap intervals can be computed later (the first GPU runs saved totals only).

Resumable: every answered prompt is appended to ``<stem>.answers.jsonl`` at once; a rerun asks
only the prompts that are missing. Output (in ``--out-dir``):
  <stem>.rows.csv     one row per observation (and per rule agent's prediction)
  <stem>.json         accuracy per subset, call counts, settings
Example (pilot):
  uv run python scripts/llm_replay.py --client cloudflare:@cf/meta/llama-3.3-70b-instruct-fp8-fast \
      --label llama-3.3-70b --sample 1000 --temperature 1.0 --max-calls 3000 --spend-cap 20
"""

from __future__ import annotations

import argparse
import csv
import json
import random
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from namegame import empirical as emp
from namegame.llm import (
    BudgetedClient,
    BudgetExceeded,
    CallBudget,
    CallStats,
    LLMAgent,
    make_client,
)

DATA = Path(__file__).resolve().parents[1] / "data/cache/ref/NameGame-2015-2018-all.tsv"
KINDS = ("threshold", "imitate", "optimize", "optimize_recent_tie")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--client", required=True)
    ap.add_argument("--label", required=True)
    ap.add_argument("--mode", choices=["memory", "history"], default="memory")
    ap.add_argument("--temperature", type=float, default=None)
    ap.add_argument(
        "--seed",
        type=int,
        default=2026,
        help="seed of the row sample; with Workers AI also the sampling seed",
    )
    ap.add_argument("--run", default="s0", help="name of this repeat (s0, s1, s2)")
    ap.add_argument("--sample", type=int, default=0, help="random subset of observations (0 = all)")
    ap.add_argument("--workers", type=int, default=24)
    ap.add_argument("--max-calls", type=int, required=True)
    ap.add_argument("--max-tokens", type=int, default=16)
    ap.add_argument("--ledger", default="results/cf_ledger.csv")
    ap.add_argument("--spend-cap", type=float, default=0.0)
    ap.add_argument("--rpm", type=int, default=300)
    ap.add_argument("--hedge", type=float, default=0.0, help="resend calls slower than this (s)")
    ap.add_argument("--out-dir", default="results/workers_ai")
    a = ap.parse_args()

    experiments = emp.load_interactions(DATA)
    obs = emp.replay(experiments, 12, KINDS)
    if a.sample:
        obs = random.Random(f"replay-sample|{a.seed}").sample(obs, a.sample)
    cf = None
    if a.client.startswith(("cloudflare:", "perplexity:")):
        cf = {
            "ledger": Path(a.ledger),
            "label": a.label,
            "spend_cap": a.spend_cap,
            "rpm": a.rpm,
            "seed": a.seed + int(a.run.lstrip("s") or 0),
            "hedge_after": a.hedge,
        }
    inner = make_client(a.client, a.temperature, a.max_tokens, "max_tokens", cf)
    budget = CallBudget(a.max_calls)
    client = BudgetedClient(inner, budget)
    stats = CallStats()

    def agent_for(o) -> LLMAgent:
        ag = LLMAgent(12, client, a.mode, stats)
        ag.memory = list(o.memory)
        ag.history = list(o.history)
        return ag

    prompts: dict[str, object] = {}
    for o in obs:
        prompts.setdefault(agent_for(o).build_prompt(), o)
    out = Path(a.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    stem = out / f"{a.label}_replay_{a.mode}_{a.run}"
    ans_path = Path(f"{stem}.answers.jsonl")
    answers: dict[str, dict] = {}
    if ans_path.exists():
        for line in ans_path.read_text().splitlines():
            r = json.loads(line)
            answers[r["prompt"]] = r
    todo = [p for p in prompts if p not in answers]
    print(
        f"{a.label} {a.mode} {a.run}: {len(obs)} observations, {len(prompts)} unique prompts, "
        f"{len(todo)} to ask",
        flush=True,
    )
    lock = threading.Lock()
    t0 = time.time()
    done = {"n": 0}

    def ask(p: str) -> None:
        o = prompts[p]
        fb0 = stats.fallbacks
        name = agent_for(o).choose(random.Random(0))
        rec = {"prompt": p, "name": name, "fallback": int(stats.fallbacks > fb0)}
        with lock:
            with ans_path.open("a") as f:
                f.write(json.dumps(rec) + "\n")
            answers[p] = rec
            done["n"] += 1
            if done["n"] % 500 == 0:
                print(f"  {done['n']}/{len(todo)} in {time.time() - t0:.0f}s", flush=True)

    stopped = ""
    try:
        with ThreadPoolExecutor(a.workers) as ex:
            list(ex.map(ask, todo))
    except BudgetExceeded as e:
        stopped = str(e)
    finally:
        if hasattr(inner, "flush"):
            inner.flush()
    wall = time.time() - t0

    rows, acc = [], {}
    for o in obs:
        rec = answers.get(agent_for(o).build_prompt())
        if rec is None:
            continue
        row = {
            "exp_id": o.exp_id, "source": o.source, "round": o.round, "observed": o.name,
            "llm": rec["name"], "llm_hit": int(rec["name"] == o.name), "fallback": rec["fallback"],
        }  # fmt: skip
        for k in KINDS:
            row[f"{k}_pred"] = o.predicted[k] or ""
        rows.append(row)
    if rows:
        with Path(f"{stem}.rows.csv").open("w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
            w.writeheader()
            w.writerows(rows)
    for label, lo in (("all rounds", 0), ("rounds > 12", 12)):
        sub = [r for r in rows if r["round"] > lo]
        acc[f"{label} | llm"] = _acc(sub, lambda r: r["llm_hit"])
        for k in KINDS:
            det = [r for r in sub if r[f"{k}_pred"]]
            acc[f"{label} | {k}"] = _acc(det, lambda r, k=k: r[f"{k}_pred"] == r["observed"])
            acc[f"{label} | llm on rows where {k} is deterministic"] = _acc(
                det, lambda r: r["llm_hit"]
            )
    meta = {
        "client": inner.name, "label": a.label, "mode": a.mode, "run": a.run,
        "temperature": a.temperature, "max_tokens": a.max_tokens, "sample": a.sample,
        "observations": len(rows), "unique_prompts": len(prompts), "asked_now": done["n"],
        "calls": stats.calls, "retries": stats.retries, "fallbacks": stats.fallbacks,
        "fallback_rate": round(stats.fallbacks / max(1, len(answers)), 4),
        "wall_seconds": round(wall, 1), "rate_limited_429": getattr(inner, "rate_limited", 0),
        "stopped_reason": stopped, "accuracy": acc,
        "tokens_in": budget.tokens_in, "tokens_out": budget.tokens_out,
    }  # fmt: skip
    Path(f"{stem}.json").write_text(json.dumps(meta, indent=1) + "\n")
    print(
        json.dumps(
            {k: acc[k] for k in ("rounds > 12 | llm", "rounds > 12 | threshold") if k in acc}
        )
    )
    print(
        f"calls {stats.calls} fallbacks {stats.fallbacks} wall {wall:.0f}s "
        f"429s {meta['rate_limited_429']}"
    )


def _acc(rows: list[dict], hit) -> dict:
    n = len(rows)
    hits = sum(int(hit(r)) for r in rows)
    return {"hits": hits, "n": n, "accuracy": round(hits / n, 4) if n else None}


if __name__ == "__main__":
    main()
