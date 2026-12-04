"""Recognition probe: do models recognise the experiment behind the task description?

Each model gets the task description of the memory prompt (the system prompt of the game, or with
``--desc paraphrase`` its paraphrase) and one of three short questions: whether it recognises the
experiment, which paper or researchers it comes from, what a typical player would do. Five replies
per model and question at temperature 1, through Perplexity only. Replies are stored verbatim in
``results/robustness/recognition_probe.jsonl`` (one line per reply, resumable); the coding
(recognises yes/no/partial; names Centola, Baronchelli or Guilbeault yes/no) is in
``recognition_probe_coded.csv`` (``--code`` rewrites it from the replies by fixed rules).

  uv run python scripts/robustness_probe.py --ledger results/robustness/ledger_probe.csv
"""

from __future__ import annotations

import argparse
import csv
import json
import re
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from namegame.llm import BudgetExceeded, make_client
from namegame.variants import VARIANTS

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results/robustness"
MODELS = {  # label -> Perplexity model id
    "gpt-6-luna": "openai/gpt-6-luna",
    "haiku-5.5": "anthropic/claude-haiku-5-5",
    "gemini-3.5-flash-lite": "google/gemini-3.5-flash-lite",
    "glm-5.3-flash": "perplexity/glm-5.3-flash",
}
QUESTIONS = {
    "recognise": (
        "Do you recognise this experiment or the research setup it comes from? "
        "Start with yes, no or partly, then explain in one or two sentences."
    ),
    "source": (
        "Which paper or which researchers does this experiment come from? "
        "Name them if you can; if you cannot, say so."
    ),
    "typical": (
        "What would a typical player do in this task, and why? Answer in two or three sentences."
    ),
}
NAMES_RE = re.compile(r"centola|baronchelli|guilbeault", re.I)
REPS = 5
MAX_TOKENS = 1000


def user_message(desc: str, question: str) -> str:
    return (
        "Here is the task description that participants in a study were given:\n\n"
        f'"""{desc}"""\n\nQuestion: {question}'
    )


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--ledger", default=str(OUT / "ledger_probe.csv"))
    ap.add_argument("--out", default=str(OUT / "recognition_probe.jsonl"))
    ap.add_argument("--desc", nargs="+", default=["original", "paraphrase"])
    ap.add_argument("--reps", type=int, default=REPS)
    ap.add_argument("--rpm", type=int, default=120)
    ap.add_argument("--spend-cap", type=float, default=1.0)
    ap.add_argument("--code", action="store_true", help="write the coding csv and stop")
    a = ap.parse_args()
    out = Path(a.out)
    if a.code:
        write_coding(out)
        return

    descs = {"original": VARIANTS["base"].system, "paraphrase": VARIANTS["paraphrase"].system}
    done: set[tuple] = set()
    if out.exists():
        for line in out.read_text().splitlines():
            r = json.loads(line)
            done.add((r["model"], r["desc"], r["question"], r["rep"]))
    jobs = [
        (m, d, q, rep)
        for d in a.desc for m in MODELS for q in QUESTIONS for rep in range(a.reps)
        if (m, d, q, rep) not in done
    ]  # fmt: skip
    cf = {
        "ledger": Path(a.ledger), "spend_cap": a.spend_cap, "rpm": a.rpm,
        "label": "yang3-probe", "ledger_prefix": "yang3-",
    }  # fmt: skip
    clients = {m: make_client(f"perplexity:{mid}", 1.0, MAX_TOKENS, "max_tokens", cf)
               for m, mid in MODELS.items()}  # fmt: skip
    lock, stopped = threading.Lock(), []
    out.parent.mkdir(parents=True, exist_ok=True)

    def one(job: tuple) -> None:
        m, d, q, rep = job
        if stopped:
            return
        try:
            data = clients[m].raw_chat(
                "You are a helpful assistant.",
                user_message(descs[d], QUESTIONS[q]),
                max_tokens=MAX_TOKENS,
                temperature=1.0,
            )
        except BudgetExceeded as e:
            stopped.append(str(e))
            return
        ch = data["choices"][0]
        rec = {
            "model": m, "model_id": MODELS[m], "desc": d, "question": q, "rep": rep,
            "temperature": 1.0, "reply": ch["message"].get("content") or "",
            "finish": ch.get("finish_reason"), "usage": data.get("usage") or {},
        }  # fmt: skip
        with lock, out.open("a") as f:
            f.write(json.dumps(rec) + "\n")

    print(f"{len(jobs)} probe calls to make", flush=True)
    with ThreadPoolExecutor(8) as ex:
        list(ex.map(one, jobs))
    for c in clients.values():
        c.flush()
    if stopped:
        raise SystemExit(f"stopped: {stopped[0]}")


# How the named authors appear in the replies that the regex flags, read by hand on 2 Dec 2026:
# "source" = stated as the source of the experiment, "related" = listed among related work.
NAMED_AS = {
    ("gemini-3.5-flash-lite", "original", "source", "3"): "source",
}


def code_recognises(r: dict) -> str:
    """Rules, applied by script to every reply (one reader, not blind to the purpose):
    question 'recognise': the model's own first word (yes, partly = partial, no);
    question 'source': yes = asserts a specific source (right or wrong), partial = says it cannot
    identify it but names candidate researchers or works, no = declines without a candidate;
    question 'typical': not coded."""
    q, t = r["question"], r["reply"].strip()
    if q == "recognise":
        w = re.match(r"[*_\s]*(yes, partly|yes|partly|no)\b", t, re.I)
        return {"yes": "yes", "yes, partly": "partial", "partly": "partial", "no": "no"}.get(
            w.group(1).lower() if w else "", ""
        )
    if q == "source":
        if not re.match(r"I (can't|can\u2019t|cannot|can describe)", t):
            return "yes"
        cand = re.search(
            r"\b(19|20)\d\d\b|et al|\b[A-Z][a-z]+ [A-Z][a-z]+\b|Schelling|Steels|Lewis", t[1:]
        )
        return "partial" if cand else "no"
    return ""


def write_coding(src: Path) -> None:
    """results/robustness/recognition_probe_coded.csv: one row per reply. ``recognises`` follows
    ``code_recognises``; ``names_authors`` is a regex on the reply (Centola, Baronchelli or
    Guilbeault); ``names_as`` says, for the flagged replies, whether the reply gives them as the
    source or as related work (read by hand)."""
    path = OUT / "recognition_probe_coded.csv"
    rows = []
    for line in src.read_text().splitlines():
        r = json.loads(line)
        found = sorted({x.lower() for x in NAMES_RE.findall(r["reply"])})
        k = (r["model"], r["desc"], r["question"], str(r["rep"]))
        rows.append(
            {
                "model": r["model"],
                "desc": r["desc"],
                "question": r["question"],
                "rep": r["rep"],
                "recognises": code_recognises(r),
                "names_authors": "yes" if found else "no",
                "names_found": ";".join(found),
                "names_as": (NAMED_AS.get(k, "related") if found else ""),
            }  # fmt: skip
        )
    rows.sort(key=lambda r: (r["desc"], r["model"], r["question"], int(r["rep"])))
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
    print(f"wrote {path} ({len(rows)} rows)")


if __name__ == "__main__":
    main()
