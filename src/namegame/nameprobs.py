"""The probability a language model gives each candidate name as its whole answer.

Charles Yang asked (call of 25 Nov 2026) to read, for every replayed choice, how likely the model
finds each name in the player's memory, and to compare that with the name it writes: an agent
that always takes its most probable name behaves like the optimizing agent, one that samples from
a spread-out distribution like a probability-matching agent.

Workers AI returns, for most models, the ``top_logprobs`` (at most 20) of every generated token.
A name is usually several tokens, and the same name can be spelled by several token sequences
(Llama 4 Scout writes "maria" as "m"+"aria" with probability 0.94 and as "mar"+"ia" with 0.05). So
the probability of the answer "maria" is a sum over token paths, and it is computed by a search
over text prefixes instead of a product along one path:

* the node for a text prefix ``s`` (letters only, lower case) holds the probability mass of all
  token sequences whose text is ``s``;
* to expand ``s`` the model is asked to continue the assistant answer ``s`` for one token
  (``continue_final_message``); each of the 20 best next tokens either ends the answer (a
  special token such as ``<|eot_id|>``, or punctuation or a newline), or extends ``s`` to a longer
  prefix of some candidate name, or leads away from every candidate;
* ``P(name)`` is the mass that reaches the end of the answer exactly at ``name``.

What is left of 1 is "other" (an answer that is no candidate). Mass in nodes below ``min_mass`` is
not expanded and is reported (``lost``). The server tokenises a text prefix its own way, so a path
that used non-standard tokens is continued from the standard tokenisation of its text; the
calibration against sampled replies (``scripts/three_experiments.py``) is the check.

Models without logprobs (Workers AI returns ``logprobs: null`` for Qwen2.5 Coder 32B) get a Monte
Carlo estimate instead: ``mc_name_probs`` from replies sampled at temperature 1.
"""

from __future__ import annotations

import math
import re
from collections import Counter, defaultdict
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass, field

from .llm import parse_name

SPECIAL_RE = re.compile(r"^<.*>$")  # <|eot_id|>, <turn|>, <|eot|>, <|im_end|>
LETTERS_RE = re.compile(r"^[a-z]+$")

# (token text, probability) pairs of the best next tokens after a given text prefix
Fetch = Callable[[str], Sequence[tuple[str, float]]]


@dataclass
class NameProbs:
    p: dict[str, float]  # candidate -> probability that the whole answer is that name
    calls: int = 0  # distinct prefixes expanded
    junk_end: float = 0.0  # mass that ended on punctuation or a newline (counted for the name)
    lost: float = 0.0  # mass in nodes below ``min_mass`` that were not expanded
    other: float = 0.0  # 1 - sum(p)
    detail: dict[str, float] = field(default_factory=dict)

    @property
    def argmax(self) -> str | None:
        return max(self.p, key=self.p.get) if self.p and max(self.p.values()) > 0 else None


def _classify(tok: str, first: bool) -> tuple[str, str]:
    """``("end", "")`` for a special token, ``("junk", "")`` for punctuation, digits or a newline
    (the answer ends there), ``("ext", letters)`` for a word piece, else ``("skip", "")``."""
    if SPECIAL_RE.match(tok):
        return "end", ""
    t = tok.lstrip() if first else tok  # a space before the first piece is not part of the name
    if t == "":
        return "skip", ""
    low = t.lower()
    if LETTERS_RE.match(low):
        return "ext", low
    if not any(ch.isalpha() for ch in low):
        return "junk", ""
    return "skip", ""


def score_names(fetch: Fetch, candidates: Iterable[str], min_mass: float = 1e-5) -> NameProbs:
    """Probability of each candidate as the whole answer, by search over text prefixes.

    ``fetch(prefix)`` returns the (token, probability) pairs of the best next tokens after the
    assistant answer ``prefix`` (``""`` for the first token). Candidates are lower-case a-z words.
    """
    cands = sorted({c for c in candidates if LETTERS_RE.match(c)})
    mass: dict[str, float] = defaultdict(float)
    mass[""] = 1.0
    end: dict[str, float] = defaultdict(float)
    out = NameProbs(p={c: 0.0 for c in cands})
    if not cands:
        out.other = 1.0
        return out
    expanded = 0
    for length in range(max(map(len, cands)) + 1):
        for s in [k for k in list(mass) if len(k) == length]:
            m = mass[s]
            if m < min_mass:
                out.lost += m
                continue
            expanded += 1
            for tok, prob in fetch(s):
                kind, low = _classify(tok, first=not s)
                if kind == "end":
                    end[s] += m * prob
                elif kind == "junk":
                    end[s] += m * prob
                    out.junk_end += m * prob
                elif kind == "ext" and any(c.startswith(s + low) for c in cands):
                    mass[s + low] += m * prob
    out.calls = expanded
    for c in cands:
        out.p[c] = end.get(c, 0.0)
    out.other = max(0.0, 1.0 - sum(out.p.values()))
    return out


def tokens_from_choice(choice: dict) -> list[tuple[str, float]]:
    """(token, probability) of the first generated position of an API ``choices[0]``."""
    content = ((choice.get("logprobs") or {}).get("content")) or []
    if not content:
        return []
    return [(t["token"], math.exp(t["logprob"])) for t in content[0].get("top_logprobs", [])]


def path_probability(choice: dict) -> float | None:
    """Probability of the single token path that was generated (product over its tokens)."""
    content = ((choice.get("logprobs") or {}).get("content")) or []
    if not content:
        return None
    return math.exp(sum(t["logprob"] for t in content))


def mc_name_probs(replies: Iterable[str], candidates: Iterable[str]) -> NameProbs:
    """Share of sampled replies that parse to each candidate (unbiased, resolution 1/n);
    replies that are no candidate, or not one word, count as "other"."""
    names = [parse_name(r) for r in replies]
    n = len(names)
    cands = sorted(set(candidates))
    cnt = Counter(x for x in names if x is not None)
    p = {c: cnt[c] / n if n else 0.0 for c in cands}
    return NameProbs(p=p, calls=n, other=1.0 - sum(p.values()) if n else 1.0)
