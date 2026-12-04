"""Temperature-0 next-choice replay on a fixed sample of rows, for the robustness variants.

The sample is 2,000 rows of the recorded human games from round 13 on where the threshold agent
makes a prediction, drawn once with a fixed seed from the row order of the main replay
(``results/three_experiments/replay_t0/<base label>-<mode>.rows.csv``); every variant gets the same
rows. The baseline reply of the same row is read from that file, so a variant and the baseline are
compared row by row. A variant can change the prompt wording (``--variant paraphrase``) and/or
replace every name by a pseudo-word of its game (``--names neutral``, one map per recorded game).

Output (``--out-dir``, default ``results/robustness``): ``replay_<label>-<mode>.rows.csv``,
``.json`` (settings, counts, spend) and ``.jsonl`` (one reply per line, resumable). Spend goes to
``--ledger`` and stops at ``--spend-cap``. Perplexity only.

  uv run python scripts/robustness_replay.py --client perplexity:openai/gpt-6-luna \\
      --label gpt-6-luna-paraphrase --mode memory --variant paraphrase --ledger ...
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
from namegame.llm import BudgetExceeded, LLMAgent, make_client, parse_name
from namegame.pseudonames import NameMap, reserved_words
from namegame.variants import VARIANTS, select_variant

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data/cache/ref/NameGame-2015-2018-all.tsv"
KINDS = ("threshold", "imitate", "optimize", "optimize_recent_tie")
BASE_DIR = ROOT / "results/three_experiments/replay_t0"
SAMPLE_SEED = "robustness-replay-2000"


def sample_indices(rows: list[dict], n: int) -> list[int]:
    """Row indices of a fixed random sample: round 13 on, with a threshold-agent prediction."""
    ok = [i for i, r in enumerate(rows) if int(r["round"]) >= 13 and r["threshold_pred"]]
    pick = random.Random(SAMPLE_SEED).sample(ok, min(n, len(ok)))
    return sorted(pick)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--client", required=True)
    ap.add_argument("--label", required=True)
    ap.add_argument("--base-label", default="gpt-6-luna", help="label of the main replay")
    ap.add_argument("--mode", choices=["memory", "history"], default="memory")
    ap.add_argument("--variant", choices=sorted(VARIANTS), default="base")
    ap.add_argument("--names", choices=["real", "neutral"], default="real")
    ap.add_argument("--sample", type=int, default=2000)
    ap.add_argument("--workers", type=int, default=24)
    ap.add_argument("--rpm", type=int, default=300)
    ap.add_argument("--spend-cap", type=float, default=3.0)
    ap.add_argument("--ledger", required=True)
    ap.add_argument("--out-dir", default=str(ROOT / "results/robustness"))
    ap.add_argument("--limit", type=int, default=0, help="first N sampled rows only (pilot)")
    a = ap.parse_args()
    if not a.client.startswith("perplexity:"):
        ap.error("this block runs on Perplexity only")

    with (BASE_DIR / f"{a.base_label}-{a.mode}.rows.csv").open(newline="") as f:
        base = list(csv.DictReader(f))
    obs = emp.replay(emp.load_interactions(DATA), 12, KINDS)
    assert len(obs) == len(base) and all(
        (o.exp_id, str(o.round), o.name) == (r["exp_id"], r["round"], r["observed"])
        for o, r in zip(obs, base, strict=True)
    ), "the main replay rows are not in the replay order"
    idx = sample_indices(base, a.sample)
    if a.limit:
        idx = idx[: a.limit]

    real = {x for o in obs for x in (*o.memory, o.name)} | {
        x for o in obs for p in o.history for x in p
    }
    reserved = reserved_words(real)
    maps: dict[str, NameMap] = {}
    if a.names == "neutral":
        per_game: dict[str, set[str]] = {}
        for o in obs:
            s = per_game.setdefault(o.exp_id, set())
            s.add(o.name)
            s.update(o.memory)
            s.update(x for p in o.history for x in p)
        maps = {g: NameMap(f"replay|{g}", s, reserved) for g, s in per_game.items()}

    variant = select_variant(a.variant)
    variant = None if a.variant == "base" else variant
    out = Path(a.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    stem = out / f"replay_{a.label}-{a.mode}"
    cf = {
        "ledger": Path(a.ledger), "spend_cap": a.spend_cap, "rpm": a.rpm,
        "label": f"yang3-rob-replay-{a.label}-{a.mode}", "ledger_prefix": "yang3-",
    }  # fmt: skip
    client = make_client(a.client, 0.0, 16, "max_tokens", cf)
    system = (variant or VARIANTS["base"]).system
    cache = Path(f"{stem}.jsonl")
    done: dict[int, dict] = {}
    if cache.exists():
        for line in cache.read_text().splitlines():
            try:
                r = json.loads(line)
                done[r["i"]] = r
            except (json.JSONDecodeError, KeyError):
                continue
    agent = LLMAgent(12, None, a.mode, variant=variant)  # only builds the prompt
    lock, t0, stopped = threading.Lock(), time.time(), []

    def prompt_of(i: int) -> str:
        o = obs[i]
        nm = maps.get(o.exp_id)
        agent.memory = nm.names(o.memory) if nm else list(o.memory)
        agent.history = nm.history(o.history) if nm else list(o.history)
        return agent.build_prompt()

    def one(i: int) -> None:
        if stopped:
            return
        try:
            d = client.raw_chat(system, prompt_of(i), max_tokens=16, temperature=0)
        except BudgetExceeded as e:
            stopped.append(str(e))
            return
        ch = d["choices"][0]
        rec = {
            "i": i,
            "reply": ch["message"].get("content") or "",
            "finish": ch.get("finish_reason"),
        }
        with lock, cache.open("a") as f:
            f.write(json.dumps(rec) + "\n")
        done[i] = rec

    todo = [i for i in idx if i not in done]
    print(f"{a.label}-{a.mode}: {len(idx)} sampled rows, {len(todo)} to ask", flush=True)
    with ThreadPoolExecutor(a.workers) as ex:
        list(ex.map(one, todo))
    client.flush()

    rows = []
    for i in idx:
        r, o = done.get(i), obs[i]
        if r is None:
            continue
        nm = maps.get(o.exp_id)
        shown_memory = nm.names(o.memory) if nm else list(o.memory)
        name = parse_name(r["reply"])
        fb = name is None
        if fb:
            name = shown_memory[0]
        target = nm(o.name) if nm else o.name
        row = {
            "row": i, "exp_id": o.exp_id, "source": o.source, "round": o.round, "observed": o.name,
            "reply": r["reply"], "llm": name, "llm_hit": int(name == target), "fallback": int(fb),
            "in_token_set": int(name in nm.tokens) if nm else "",
            "real_name_reply": int(name in nm.originals) if nm else "",
            "baseline_llm": base[i]["llm"], "baseline_hit": base[i]["llm_hit"],
            "threshold_pred": o.predicted["threshold"] or "",
        }  # fmt: skip
        row["threshold_hit"] = int(row["threshold_pred"] == o.name)
        pred = nm(row["threshold_pred"]) if nm else row["threshold_pred"]
        row["llm_eq_threshold"] = int(name == pred)
        row["baseline_eq_threshold"] = int(base[i]["llm"] == row["threshold_pred"])
        rows.append(row)
    if rows:
        with Path(f"{stem}.rows.csv").open("w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
            w.writeheader()
            w.writerows(rows)
    meta = {
        "client": client.name, "label": a.label, "mode": a.mode, "variant": a.variant,
        "names": a.names, "temperature": 0, "sample": len(idx), "answered": len(rows),
        "fallbacks": sum(r["fallback"] for r in rows),
        "replies_outside_token_set": sum(r["in_token_set"] == 0 for r in rows) if maps else None,
        "real_name_replies": sum(r["real_name_reply"] == 1 for r in rows) if maps else None,
        "rate_limited_429": client.rate_limited, "wall_seconds": round(time.time() - t0, 1),
        "stopped_reason": stopped[0] if stopped else "", "sample_seed": SAMPLE_SEED,
    }  # fmt: skip
    Path(f"{stem}.json").write_text(json.dumps(meta, indent=1) + "\n")
    print(json.dumps(meta))
    if stopped:
        raise SystemExit(f"stopped: {stopped[0]}")


if __name__ == "__main__":
    main()
