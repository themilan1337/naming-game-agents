"""Rounds to convergence and critical mass with agents seeded from the recorded human games.

Yang's second and third core results (call of 25 Nov 2026), with his seeding (the first 12 valid
rounds of a recorded player are replayed into every agent's memory, ``namegame.seeded``):

``convergence``  N agents (24, 48, 96) play on a complete network until at most 2 players write a
                 name other than the most used one (as in SI Table S8). Rounds are counted after the
                 seeds (``converged_round``) and from the start of the human game
                 (``total_round`` = 12 + ``converged_round``; humans take about 20 to 30).
``critmass``     The 2018 design: L learners (18) play to convergence, then k committed players who
                 always write one new name join and the game continues for ``--post-rounds`` rounds
                 (the learners have flipped when at most 2 of them write another name than the new
                 one). One converged network per game is forked for every k (paired comparison).

Agents are rule agents (``--agents threshold imitate optimize optimize_recent_tie luce``, run in
processes) or a language model (``--client cloudflare:<id> --mode memory|history
--temperature 1``, run in threads, one JSON line per finished unit so that a rerun resumes).
Spend goes to the ledger under labels ``yang3-*``.
"""

from __future__ import annotations

import argparse
import contextlib
import copy
import csv
import json
import random
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from multiprocessing import Pool
from pathlib import Path

from namegame import empirical as emp
from namegame.agents import ConfederateAgent, make_agent
from namegame.llm import (
    BudgetedClient,
    BudgetExceeded,
    CallBudget,
    CallStats,
    LLMAgent,
    make_client,
)
from namegame.networks import complete_network
from namegame.pseudonames import NameMap, reserved_words
from namegame.seeded import draw_seeds, human_seed_bank, play_seeded, seed_agents
from namegame.variants import VARIANTS, select_variant

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data/cache/ref/NameGame-2015-2018-all.tsv"
SOURCES = {"2015": "CB2015", "2018": "CBBB2018"}
M = 12
SEED_ROUNDS = 12
NEW_NAMES = ["rachel", "david", "mary", "anna", "john", "chris", "emma", "sarah", "jessica"]
_BANKS: dict[str, dict] = {}
_RESERVED: set[str] = set()


def banks() -> dict[str, dict]:
    if not _BANKS:
        ex = emp.load_interactions(DATA)
        for short, src in SOURCES.items():
            _BANKS[short] = human_seed_bank(ex, src, SEED_ROUNDS)
    return _BANKS


def reserved() -> frozenset[str]:
    """Words a neutral-name token must not equal: every real name of the data, the committed
    names, dictionary words (robustness block)."""
    if not _RESERVED:
        names = set(NEW_NAMES) | {"zoe"}
        if DATA.exists():
            names |= {
                n for rows in emp.load_interactions(DATA).values() for r in rows
                for n in (r.a_name, r.b_name)
            }  # fmt: skip
        else:
            names |= {
                x for b in banks().values() for ps in b.values() for p in ps for q in p for x in q
            }
        _RESERVED.update(reserved_words(names))
    return frozenset(_RESERVED)


def name_map(task: dict, key: str, seeds) -> NameMap | None:
    """The per-game map to pseudo-word tokens when the task asks for neutral names."""
    if task.get("names") != "neutral":
        return None
    names = {x for pairs in seeds for pair in pairs for x in pair} | set(NEW_NAMES) | {"zoe"}
    return NameMap(key, names, reserved())


def traj(run, attr: str = "top_share") -> str:
    return json.dumps([round(getattr(r, attr), 3) for r in run.rounds], separators=(",", ":"))


def llm_agent(who, nm: NameMap | None = None) -> LLMAgent:
    """``who`` is ``(client, mode, stats)`` or ``(client, mode, stats, opts)``; ``opts`` may hold
    ``variant`` (a prompt variant key). ``nm`` is the game's neutral-name map, if any."""
    client, mode, stats, *rest = who
    variant = select_variant((rest[0] if rest else {}).get("variant"))
    variant = None if variant is VARIANTS["base"] else variant  # the main prompts, untouched
    kw = {"token_set": nm.tokens, "originals": nm.originals} if nm else {}
    return LLMAgent(M, client, mode, stats, variant=variant, **kw)


def seeded_agents(who, n: int, seeds, nm: NameMap | None = None):
    """``who`` is a rule agent kind or a language-model tuple (see ``llm_agent``)."""
    if isinstance(who, str):
        agents = [make_agent(who, M) for _ in range(n)]
    else:
        agents = [llm_agent(who, nm) for _ in range(n)]
    seed_agents(agents, [nm.pairs(p) for p in seeds] if nm else seeds)
    return agents


def clone(agent, who):
    if isinstance(who, str):
        return copy.deepcopy(agent)
    c = llm_agent(who)
    c.token_set, c.originals = agent.token_set, agent.originals
    c.memory, c.history = list(agent.memory), list(agent.history)
    return c


def convergence_unit(task: dict, who=None, executor=None) -> dict:
    kind, src, n, g = task["agent"], task["set"], task["n"], task["game"]
    rk = task.get("rng_agent", kind)  # a variant run keeps the pairing stream of its main run
    who = who if who is not None else kind
    used, seeds = draw_seeds(banks()[src], n, random.Random(f"seeds|{src}|{n}|{g}"))
    rng = random.Random(f"conv|{rk}|{src}|{n}|{g}")
    nm = name_map(task, f"conv|{src}|{n}|{g}", seeds)
    agents = seeded_agents(who, n, seeds, nm)
    run = play_seeded(agents, complete_network(n), rng, task["max_rounds"], executor=executor)
    cr = run.converged_round
    return {
        **{k: v for k, v in task.items() if k not in ("max_rounds", "rng_agent")},
        "seed_games": "+".join(u.split("-")[1] for u in used),
        "converged_round": cr if cr is not None else "",
        "total_round": SEED_ROUNDS + cr if cr is not None else "",
        "rounds_played": run.n_rounds,
        "final_top_share": round(run.rounds[-1].top_share, 3),
        "top_share_by_round": traj(run),
    }


def critmass_unit(task: dict, who=None, executor=None) -> list[dict]:
    """One game of the 2018 design; returns one row per committed count k."""
    kind, src, L, g = task["agent"], task["set"], task["learners"], task["game"]
    rk = task.get("rng_agent", kind)
    who = who if who is not None else kind
    used, seeds = draw_seeds(banks()[src], L, random.Random(f"seeds|{src}|{L}|{g}"))
    rng = random.Random(f"cm1|{rk}|{src}|{L}|{g}")
    nm = name_map(task, f"cm|{src}|{L}|{g}", seeds)
    learners = seeded_agents(who, L, seeds, nm)
    run1 = play_seeded(learners, complete_network(L), rng, task["max_rounds"], executor=executor)
    seen = {x for a in learners for x in a.memory}
    old = (run1.final_names.most_common(1) or [("", 0)])[0][0]
    pool, zoe = (nm.names(NEW_NAMES), nm("zoe")) if nm else (NEW_NAMES, "zoe")
    new = next((x for x in pool if x not in seen and x != old), zoe)
    p1 = run1.converged_round

    def fork(k: int) -> dict:
        rng2 = random.Random(f"cm2|{rk}|{src}|{L}|{g}|{k}")
        agents = [clone(a, who) for a in learners] + [ConfederateAgent(new) for _ in range(k)]
        if executor is None:
            run = play_seeded(
                agents, complete_network(L + k), rng2, task["post_rounds"], new_name=new
            )
        else:  # a language model: every fork has its own thread pool and runs at the same time
            with ThreadPoolExecutor(L + k) as ex:
                run = play_seeded(
                    agents, complete_network(L + k), rng2, task["post_rounds"], new_name=new,
                    executor=ex,
                )  # fmt: skip
        fr = run.converged_round
        return {
            "agent": kind, "set": src, "learners": L, "k_committed": k,
            "fraction": round(k / (L + k), 4), "game": g,
            "seed_games": "+".join(u.split("-")[1] for u in used),
            "phase1_converged_round": p1 if p1 is not None else "",
            "phase1_rounds": run1.n_rounds, "old_name": old, "new_name": new,
            "flipped": int(fr is not None), "flip_round": fr if fr is not None else "",
            "rounds_played": run.n_rounds, "final_new_share": round(run.rounds[-1].new_share, 3),
            "new_share_by_round": traj(run, "new_share"),
        }  # fmt: skip

    if executor is None:
        return [fork(k) for k in task["ks"]]
    with ThreadPoolExecutor(len(task["ks"])) as pool:
        return list(pool.map(fork, task["ks"]))


def tipping_unit(task: dict, who=None, executor=None) -> list[dict]:
    """The design of the paper's Fig. 4B: every learner holds a full memory of one established
    name, k committed players (N in all) always write another; no seeds from human games."""
    kind, n, g = task["agent"], task["N"], task["game"]
    who = who if who is not None else kind
    pick = random.Random(f"tip-names|{n}|{g}")
    old, new = pick.sample(NEW_NAMES, 2)

    def fork(k: int) -> dict:
        rng = random.Random(f"tip|{kind}|{n}|{g}|{k}")
        seeds = [[(old, old)] * M for _ in range(n - k)]
        agents = seeded_agents(who, n - k, seeds) + [ConfederateAgent(new) for _ in range(k)]
        with ThreadPoolExecutor(n) as ex:
            run = play_seeded(
                agents, complete_network(n), rng, task["post_rounds"], new_name=new,
                executor=ex if executor is not None else None,
            )  # fmt: skip
        fr = run.converged_round
        return {
            "agent": kind, "N": n, "k_committed": k, "fraction": round(k / n, 4), "game": g,
            "old_name": old, "new_name": new, "flipped": int(fr is not None),
            "flip_round": fr if fr is not None else "", "rounds_played": run.n_rounds,
            "final_new_share": round(run.rounds[-1].new_share, 3),
            "new_share_by_round": traj(run, "new_share"),
        }  # fmt: skip

    if executor is None:
        return [fork(k) for k in task["ks"]]
    with ThreadPoolExecutor(len(task["ks"])) as pool:
        return list(pool.map(fork, task["ks"]))


def run_rule(task: dict):
    if "N" in task:
        return tipping_unit(task)
    return critmass_unit(task) if "learners" in task else convergence_unit(task)


def write(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
    print(f"wrote {path} ({len(rows)} rows)", flush=True)


def k_grid(L: int, lo: float = 0.04, hi: float = 0.45, step: float = 0.025) -> list[int]:
    ks, f = {0}, lo
    while f <= hi + 1e-9:
        ks.add(max(1, round(L * f / (1 - f))))
        f += step
    return sorted(ks)


def tasks_for(a) -> list[dict]:
    out = _tasks_for(a)
    for (
        t
    ) in out:  # only set for variant runs, so the tasks (and rows) of the main runs are unchanged
        if getattr(a, "rng_name", ""):
            t["rng_agent"] = a.rng_name
        if getattr(a, "names", "real") == "neutral":
            t["names"] = "neutral"
    return out


def _tasks_for(a) -> list[dict]:
    out = []
    for kind in a.agents:
        for src in a.sets:
            if a.cmd == "tipping":
                for n in a.n:
                    out += [
                        {
                            "agent": kind, "set": "old", "N": n, "game": g, "ks": a.k,
                            "post_rounds": a.post_rounds,
                        }
                        for g in range(a.games)
                    ]  # fmt: skip
            elif a.cmd == "convergence":
                for n in a.n:
                    out += [
                        {"agent": kind, "set": src, "n": n, "game": g, "max_rounds": a.max_rounds}
                        for g in range(a.games)
                    ]
            else:
                for L in a.learners:
                    ks = a.k if a.k else k_grid(L)
                    out += [
                        {
                            "agent": kind, "set": src, "learners": L, "game": g, "ks": ks,
                            "max_rounds": a.max_rounds, "post_rounds": a.post_rounds,
                        }
                        for g in range(a.games)
                    ]  # fmt: skip
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("cmd", choices=["convergence", "critmass", "tipping"])
    ap.add_argument("--sets", nargs="+", default=["2015"], choices=list(SOURCES))
    ap.add_argument("--agents", nargs="+", default=[])
    ap.add_argument("--client", default="")
    ap.add_argument("--mode", choices=["memory", "history"], default="memory")
    ap.add_argument("--label", default="")
    ap.add_argument("--temperature", type=float, default=1.0)
    ap.add_argument(
        "--variant", choices=sorted(VARIANTS), default="base",
        help="prompt wording: base (all main runs) or paraphrase (robustness block)",
    )  # fmt: skip
    ap.add_argument(
        "--names",
        choices=["real", "neutral"],
        default="real",
        help="neutral: every name of a game is replaced by a pseudo-word token",
    )
    ap.add_argument(
        "--rng-name",
        default="",
        help="seed the pairing stream with this agent name (a variant run uses its main label)",
    )
    ap.add_argument("--n", type=int, nargs="+", default=[24, 48, 96])
    ap.add_argument("--learners", type=int, nargs="+", default=[18])
    ap.add_argument("--k", type=int, nargs="+", default=[])
    ap.add_argument("--games", type=int, default=100)
    ap.add_argument(
        "--max-rounds", type=int, default=63, help="after the 12 seed rounds (75 in all)"
    )
    ap.add_argument("--post-rounds", type=int, default=50)
    ap.add_argument("--processes", type=int, default=4)
    ap.add_argument("--parallel-games", type=int, default=4)
    ap.add_argument("--rpm", type=int, default=1200)
    ap.add_argument("--hedge", type=float, default=0.0)
    ap.add_argument("--spend-cap", type=float, default=600.0)
    ap.add_argument("--max-calls", type=int, default=3_000_000)
    ap.add_argument("--ledger", default=str(ROOT / "results/cf_ledger.csv"))
    ap.add_argument("--out", required=True, help="output csv (rule agents) or jsonl (LLM)")
    a = ap.parse_args()
    if bool(a.agents) == bool(a.client):
        ap.error("give either --agents (rule agents) or --client (a language model)")

    if a.agents:
        tasks = tasks_for(a)
        t0 = time.time()
        with Pool(a.processes) as pool:
            res = pool.map(run_rule, tasks, chunksize=1)
        rows = [r for x in res for r in (x if isinstance(x, list) else [x])]
        write(Path(a.out), rows)
        print(f"{len(tasks)} tasks in {time.time() - t0:.0f} s")
        return

    # --- language model ---
    label = a.label or a.client.split("/")[-1]
    full = f"{label}-{a.mode}-T{a.temperature:g}"
    cf = {
        "ledger": Path(a.ledger), "label": f"yang3-{a.cmd}-{full}", "spend_cap": a.spend_cap,
        "rpm": a.rpm, "hedge_after": a.hedge, "ledger_prefix": "yang3-",
    }  # fmt: skip
    inner = make_client(a.client, a.temperature, 16, "max_tokens", cf)
    client = BudgetedClient(inner, CallBudget(a.max_calls))
    stats = CallStats()
    who = (client, a.mode, stats, {"variant": a.variant})
    # recorded in every row of a variant run only; the main runs keep their columns
    extra = {
        k: v for k, v in (("variant", a.variant), ("names", a.names)) if v not in ("base", "real")
    }
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    done: set[str] = set()
    if out.exists():
        for line in out.read_text().splitlines():
            with contextlib.suppress(json.JSONDecodeError, KeyError):
                done.add(json.loads(line)["unit"])
    a.agents = [label]
    tasks = [t for t in tasks_for(a) if f"{full}|{unit_key(t)}" not in done]
    print(f"{full}: {len(tasks)} units to run, {len(done)} done", flush=True)
    lock, stop, t0, n_done = threading.Lock(), threading.Event(), time.time(), [0]
    failed = [0]

    def one(task: dict) -> None:
        if stop.is_set():
            return
        n = task.get("n", task.get("N", task.get("learners", 0) + max(task.get("ks", [0]))))
        try:
            with ThreadPoolExecutor(n) as ex:
                if "N" in task:
                    res = tipping_unit(task, who, ex)
                else:
                    fn = critmass_unit if "learners" in task else convergence_unit
                    res = fn(task, who, ex)
        except BudgetExceeded as e:
            print("stopped:", e, flush=True)
            stop.set()
            return
        except Exception as e:  # a failed game is not recorded; a rerun plays it again
            print(f"unit {unit_key(task)} failed: {type(e).__name__}: {e}"[:200], flush=True)
            failed[0] += 1
            return
        res = res if isinstance(res, list) else [res]
        for r in res:
            r.update(prompt=a.mode, temperature=a.temperature, **extra)
        with lock, out.open("a") as f:
            f.write(json.dumps({"unit": f"{full}|{unit_key(task)}", "rows": res}) + "\n")
            n_done[0] += 1
            print(
                f"  {n_done[0]}/{len(tasks)} {unit_key(task)} in {time.time() - t0:.0f}s",
                flush=True,
            )

    with ThreadPoolExecutor(a.parallel_games) as pool:
        list(pool.map(one, tasks))
    inner.flush()
    meta = {
        "client": inner.name, "mode": a.mode, "temperature": a.temperature, "calls": stats.calls,
        "fallbacks": stats.fallbacks, "retries": stats.retries,
        "variant": a.variant, "names": a.names, "rng_name": a.rng_name,
        "replies_outside_token_set": stats.off_set, "replies_that_are_real_names": stats.real_names,
        "rate_limited_429": inner.rate_limited,
        "request_options": getattr(inner, "options", {}),
        "max_tokens": getattr(inner, "max_tokens", None),
        "wall_seconds": round(time.time() - t0, 1), "stopped": stop.is_set(),
    }  # fmt: skip
    Path(f"{a.out}.meta.json").write_text(json.dumps(meta, indent=1) + "\n")
    print(json.dumps(meta))
    if stop.is_set():
        raise SystemExit(4)
    if failed[0]:
        raise SystemExit(5)  # some games failed: the caller reruns, finished games are kept


def unit_key(t: dict) -> str:
    n = t.get("n", t.get("N", t.get("learners")))
    return f"{t['set']}|{n}|{t['game']}"


if __name__ == "__main__":
    main()
