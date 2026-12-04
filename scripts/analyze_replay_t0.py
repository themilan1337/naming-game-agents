"""Item 2 tables: temperature-0 replay of the recorded human choices, with name probabilities.

Reads ``results/three_experiments/replay_t0/<model>-<prompt>.rows.csv`` (``replay_t0_probs.py``) and
the temperature-1 ladder rows ``results/workers_ai/replay/<ladder label>-<prompt>-s<seed>_replay_*``
and writes ``results/three_experiments/item2_*.csv``:

* ``item2_agreement.csv``: per model, prompt and game set, agreement with the person from round 13
  on, and on the rows where each rule agent is deterministic (the rule agent and the model scored on
  the same rows; differences paired), at temperature 0 and at temperature 1 (3 seeds pooled);
  95 percent intervals resample whole games.
* ``item2_name_probs.csv``: on the rows where the top name fills 5, 6 or 7 of the 12 slots, how
  peaked the model's name distribution is (see the column names in the file header comment of
  ``NOTE.md``).
* ``item2_calibration.csv``: the logprob probabilities against the names sampled at temperature 1.
"""

from __future__ import annotations

import csv
import gzip
import json
from collections import Counter
from pathlib import Path

import numpy as np

from namegame import empirical as emp
from namegame.boot import cluster_ratio

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results/three_experiments"
T0 = OUT / "replay_t0"
LADDER = ROOT / "results/workers_ai/replay"
DATA = ROOT / "data/cache/ref/NameGame-2015-2018-all.tsv"
KINDS = ("threshold", "imitate", "optimize", "optimize_recent_tie")
# (label of the temperature-0 run, label of the temperature-1 ladder run, pretty name)
MODELS = [
    ("gemma-4-26b-a4b", "gemma-4-26b-a4b", "Gemma 4 26B A4B"),
    ("llama-3.3-70b", "llama-3.3-70b-fp8", "Llama 3.3 70B fp8"),
    ("qwen2.5-coder-32b", "qwen2.5-coder-32b", "Qwen2.5 Coder 32B"),
    ("llama-4-scout", "llama-4-scout-17b-16e", "Llama 4 Scout 17B"),
    # added 27 Nov (Workers AI extension); no temperature-1 ladder run except Qwen3.8
    ("deepseek-v4.1-flash", "deepseek-v4.1-flash", "DeepSeek V4.1 Flash (no thinking)"),
    ("qwen3.8-27b", "qwen3.8-27b", "Qwen3.8 27B (no thinking)"),
    ("glm-5.3", "glm-5.3", "GLM 5.3 (low effort)"),
    ("inkling-2-small", "inkling-2-small", "Inkling 2 Small (low effort)"),
    ("gpt-oss-120b", "gpt-oss-120b", "gpt-oss 120B (low effort)"),
    ("glm-4.7-flash", "glm-4.7-flash", "GLM 4.7 Flash (no thinking)"),
    ("mistral-small-3.1-24b", "mistral-small-3.1-24b", "Mistral Small 3.1 24B"),
    ("llama-3.1-8b-fp8", "llama-3.1-8b-fp8", "Llama 3.1 8B fp8"),
    # added 1 Dec (Perplexity API); no temperature-1 ladder run, no log-probabilities, and no
    # temperature-0 replay at all for gpt-6-luna-reason (it prints "missing")
    ("haiku-5.5", "haiku-5.5", "Claude Haiku 5.5 (no thinking)"),
    ("glm-5.3-flash", "glm-5.3-flash", "GLM 5.3 Flash (no thinking)"),
    ("gpt-6-luna", "gpt-6-luna", "GPT-6 Luna (no reasoning)"),
    ("gpt-6-luna-reason", "gpt-6-luna-reason", "GPT-6 Luna (low reasoning)"),
    ("sonnet-5-5", "sonnet-5-5", "Claude Sonnet 5.5 (no thinking)"),
    ("gemini-3.5-flash-lite", "gemini-3.5-flash-lite", "Gemini 3.5 Flash Lite"),
]
SETS = {"all": None, "2015": "CB2015", "2018": "CBBB2018"}


def read_rows(path: Path) -> list[dict]:
    if path.suffix == ".gz":
        with gzip.open(path, "rt", newline="") as f:
            return list(csv.DictReader(f))
    with path.open(newline="") as f:
        return list(csv.DictReader(f))


def ladder_hits(label: str, mode: str, keys: list[tuple]) -> np.ndarray | None:
    """Per-row mean over the ladder seeds of the temperature-1 hit; None when no seed finished."""
    cols = []
    for seed in (2026, 2027, 2028):
        p = LADDER / f"{label}-{mode}-s{seed}_replay_{mode}_s0.rows.csv.gz"
        if not p.exists():
            continue
        rows = read_rows(p)[: len(keys)]  # llama-3.3-70b-fp8 history s2028 has a stray last line
        if [(r["exp_id"], r["round"], r["observed"]) for r in rows] != keys:
            raise SystemExit(f"{p}: rows differ from the replay order")
        cols.append(np.array([int(r["llm_hit"]) for r in rows], dtype=float))
    return np.mean(cols, axis=0) if cols else None


def ladder_names(label: str, mode: str) -> list[list[str]]:
    out = []
    for seed in (2026, 2027, 2028):
        p = LADDER / f"{label}-{mode}-s{seed}_replay_{mode}_s0.rows.csv.gz"
        if p.exists():
            out.append([r["llm"] for r in read_rows(p)[:23852]])
    return out


def agreement_rows(model, t1label, pretty, mode, rows, hits1, games) -> list[dict]:
    rnd = np.array([int(r["round"]) for r in rows])
    src = np.array([r["source"] for r in rows])
    obs = np.array([r["observed"] for r in rows])
    hit0 = np.array([int(r["llm_hit"]) for r in rows], dtype=float)
    out = []
    for set_name, want in SETS.items():
        base = (rnd > 12) & ((src == want) if want else True)
        for subset in ("all rows", *KINDS):
            if subset == "all rows":
                m, rule_hit = base, None
            else:
                pred = np.array([r[f"{subset}_pred"] for r in rows])
                m = base & (pred != "")
                rule_hit = (pred == obs).astype(float)
            idx = np.where(m)[0]
            if len(idx) == 0:
                continue
            g = games[idx]
            row = {
                "model": pretty, "prompt": mode, "set": set_name, "subset": subset,
                "n_rows": len(idx),
            }  # fmt: skip
            est, lo, hi = cluster_ratio(g, hit0[idx])
            row.update(llm_t0=est, llm_t0_lo=lo, llm_t0_hi=hi)
            if rule_hit is not None:
                est, lo, hi = cluster_ratio(g, rule_hit[idx])
                row.update(rule=est, rule_lo=lo, rule_hi=hi)
                est, lo, hi = cluster_ratio(g, hit0[idx] - rule_hit[idx])
                row.update(diff_t0=est, diff_t0_lo=lo, diff_t0_hi=hi)
            if hits1 is not None:
                est, lo, hi = cluster_ratio(g, hits1[idx])
                row.update(llm_t1=est, llm_t1_lo=lo, llm_t1_hi=hi)
                if rule_hit is not None:
                    est, lo, hi = cluster_ratio(g, hits1[idx] - rule_hit[idx])
                    row.update(diff_t1=est, diff_t1_lo=lo, diff_t1_hi=hi)
            out.append({k: (round(v, 6) if isinstance(v, float) else v) for k, v in row.items()})
    return out


def prob_rows(pretty, mode, rows, names1, mem_counts, games, human_top) -> tuple[list[dict], dict]:
    """The 5 to 7 slot rows: peakedness of the name distribution, and the calibration check."""
    # rows with probabilities whose own memory is full with the top name in 5 to 7 slots (a history
    # prompt can be shared by rows with different memories; those are left out)
    idx = [
        i
        for i, r in enumerate(rows)
        if r.get("probs") and mem_counts[i]["full"] and 5 <= mem_counts[i]["k"] <= 7
    ]
    if not idx:
        return [], {}
    out = []
    for k_label, sel in (
        ("5", lambda c: c["k"] == 5),
        ("6", lambda c: c["k"] == 6),
        ("7", lambda c: c["k"] == 7),
        ("5 to 7", lambda c: True),
        ("5 to 7, one top name", lambda c: c["unique"]),
    ):
        ii = [i for i in idx if sel(mem_counts[i])]
        if not ii:
            continue
        g = games[ii]
        pa = np.array([float(rows[i]["prob_argmax"]) for i in ii])
        pw = np.array([float(rows[i]["prob_written"]) for i in ii])
        wa = np.array([rows[i]["llm"] == rows[i]["prob_argmax_name"] for i in ii], dtype=float)
        pm = np.array([float(rows[i]["prob_memory_names"]) for i in ii])
        po = np.array([float(rows[i]["prob_other"]) for i in ii])
        row = {"model": pretty, "prompt": mode, "top_slots": k_label, "n_rows": len(ii)}
        for name, arr in (
            ("written_is_argmax", wa), ("mean_prob_written", pw), ("mean_prob_argmax", pa),
            ("share_argmax_over_0.9", (pa > 0.9).astype(float)), ("mean_prob_memory_names", pm),
            ("mean_prob_other", po),
        ):  # fmt: skip
            est, lo, hi = cluster_ratio(g, arr)
            row.update({name: est, f"{name}_lo": lo, f"{name}_hi": hi})
        uq = [i for i in ii if mem_counts[i]["unique"]]
        if uq:
            gu = games[uq]
            pt = np.array([json.loads(rows[i]["probs"]).get(rows[i]["top_name"], 0.0) for i in uq])
            for name, arr in (
                ("model_prob_top_name", pt),
                ("human_share_top_name", human_top[uq].astype(float)),
                ("threshold_agent_prob_top_name", np.array([mem_counts[i]["k"] / 12 for i in uq])),
            ):
                est, lo, hi = cluster_ratio(gu, arr)
                row.update({name: est, f"{name}_lo": lo, f"{name}_hi": hi})
            row["optimizing_agent_prob_top_name"] = 1.0
            row["n_unique_top_rows"] = len(uq)
        if names1:  # temperature-1 names written on the same rows against the temperature-0 argmax
            same = np.array(
                [np.mean([n[i] == rows[i]["prob_argmax_name"] for n in names1]) for i in ii]
            )
            est, lo, hi = cluster_ratio(g, same)
            row.update(t1_writes_argmax=est, t1_writes_argmax_lo=lo, t1_writes_argmax_hi=hi)
        out.append({k: (round(v, 6) if isinstance(v, float) else v) for k, v in row.items()})
    cal = {}
    if names1:
        pa = np.array([float(rows[i]["prob_argmax"]) for i in idx])
        same = np.array(
            [np.mean([n[i] == rows[i]["prob_argmax_name"] for n in names1]) for i in idx]
        )
        cal = {
            "model": pretty, "prompt": mode, "n_rows": len(idx),
            "predicted_share_t1_writes_argmax": round(float(pa.mean()), 4),
            "observed_share_t1_writes_argmax": round(float(same.mean()), 4),
        }  # fmt: skip
    return out, cal


def main() -> None:
    obs = emp.replay(emp.load_interactions(DATA), 12, KINDS)
    keys = [(o.exp_id, str(o.round), o.name) for o in obs]
    games_all = np.array([o.exp_id for o in obs])
    human_top = np.array(
        [o.name == Counter(o.memory).most_common(1)[0][0] if o.memory else False for o in obs]
    )
    mem_counts = []
    for o in obs:
        c = Counter(o.memory).most_common(2)
        k = c[0][1] if c else 0
        mem_counts.append(
            {"k": k, "unique": len(c) < 2 or c[0][1] > c[1][1], "full": len(o.memory) == 12}
        )
    agree, probs, cals = [], [], []
    for t0label, t1label, pretty in MODELS:
        for mode in ("memory", "history"):
            p = T0 / f"{t0label}-{mode}.rows.csv"
            if not p.exists():
                print("missing", p)
                continue
            rows = read_rows(p)
            # a run that stopped early (rate-limited models) has the rows of the prompts it
            # answered, in replay order: they must be a subsequence of the full replay
            sel, j = [], 0
            for i, k in enumerate(keys):
                r = rows[j] if j < len(rows) else None
                if r is not None and (r["exp_id"], r["round"], r["observed"]) == k:
                    sel.append(i)
                    j += 1
            if j != len(rows):
                raise SystemExit(f"{p}: rows differ from the replay order")
            sel = np.array(sel)
            hits1 = ladder_hits(t1label, mode, keys)
            if hits1 is not None:
                hits1 = hits1[sel]
            names1 = [[n[i] for i in sel] for n in ladder_names(t1label, mode)]
            agree += agreement_rows(t0label, t1label, pretty, mode, rows, hits1, games_all[sel])
            pr, cal = prob_rows(
                pretty,
                mode,
                rows,
                names1,
                [mem_counts[i] for i in sel],
                games_all[sel],
                human_top[sel],
            )
            probs += pr
            if cal:
                cals.append(cal)
            print(pretty, mode, "done", flush=True)
    for name, rows in (
        ("item2_agreement.csv", agree), ("item2_name_probs.csv", probs),
        ("item2_calibration.csv", cals),
    ):  # fmt: skip
        if rows:
            fields = []
            for r in rows:
                for c in r:
                    if c not in fields:
                        fields.append(c)
            with (OUT / name).open("w", newline="") as f:
                w = csv.DictWriter(f, fieldnames=fields, lineterminator="\n")
                w.writeheader()
                w.writerows(rows)
            print("wrote", OUT / name, len(rows))


if __name__ == "__main__":
    main()
