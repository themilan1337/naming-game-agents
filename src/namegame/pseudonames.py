"""Neutral names: a per-game map from the recorded human names to pseudo-word tokens.

The robustness test "do models recognise the original names?" shows an agent the same game with
every name replaced by a pronounceable 4 to 5 letter pseudo-word that is neither an English word
nor a real first name of the data. The map is one bijection per game (a simulated game or a recorded
human game), so the structure of the game is untouched: names that were equal stay equal.
"""

from __future__ import annotations

import functools
import random
from collections.abc import Collection, Iterable, Sequence
from pathlib import Path

CONSONANTS = "bdfgjklmnprstvz"
VOWELS = "aeiou"
CLUSTERS = ("rk", "lt", "nd", "st", "mp", "rt", "nk", "lm", "sk", "rn", "lb", "rd")
DICTIONARIES = ("/usr/share/dict/words", "/usr/share/dict/propernames")


@functools.lru_cache(maxsize=1)
def dictionary_words() -> frozenset[str]:
    """Lowercase words of 3 to 6 letters from the system word lists (empty if there are none)."""
    out: set[str] = set()
    for p in DICTIONARIES:
        if Path(p).exists():
            for w in Path(p).read_text(errors="ignore").splitlines():
                w = w.strip().lower()
                if 3 <= len(w) <= 6 and w.isalpha() and w.isascii():
                    out.add(w)
    return frozenset(out)


def reserved_words(real_names: Iterable[str]) -> frozenset[str]:
    """Words a token must never equal: real names (of the data) and dictionary words."""
    return frozenset(real_names) | dictionary_words()


def pseudo_word(rng: random.Random) -> str:
    """CVCV, CVCVC or CVCCV: always starts with a consonant and alternates like a real word."""
    c, v = (lambda: rng.choice(CONSONANTS)), (lambda: rng.choice(VOWELS))
    shape = rng.choice(("cvcv", "cvcvc", "cvccv"))
    if shape == "cvccv":
        return c() + v() + rng.choice(CLUSTERS) + v()
    return "".join(c() if s == "c" else v() for s in shape)


class NameMap:
    """``NameMap(key, names, reserved)``: ``forward[name]`` is the token of ``name`` in the game
    ``key``. The tokens depend only on (key, set of names, reserved), not on the order of ``names``.
    A name outside the map passes through unchanged (a model may invent a name)."""

    def __init__(
        self,
        key: str,
        names: Iterable[str],
        reserved: Collection[str] = (),
        max_tries: int = 10_000,
    ) -> None:
        self.key = key
        self.forward: dict[str, str] = {}
        used: set[str] = set()
        for name in sorted(set(names)):
            rng = random.Random(f"names|{key}|{name}")
            for _ in range(max_tries):
                tok = pseudo_word(rng)
                if tok not in used and tok not in reserved:
                    break
            else:
                raise ValueError(f"no free pseudo-word for {name!r} after {max_tries} tries")
            used.add(tok)
            self.forward[name] = tok
        self.back = {t: n for n, t in self.forward.items()}
        self.tokens = frozenset(self.back)
        self.originals = frozenset(self.forward)

    def __call__(self, name: str) -> str:
        return self.forward.get(name, name)

    def pairs(self, pairs: Sequence[tuple[str, str]]) -> list[tuple[str, str]]:
        return [(self(a), self(b)) for a, b in pairs]

    history = pairs  # a history is a list of (own, heard) pairs, like a seed

    def names(self, names: Iterable[str]) -> list[str]:
        return [self(n) for n in names]
