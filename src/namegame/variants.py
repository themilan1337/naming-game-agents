"""Prompt variants for the robustness block.

``base`` is the prompt of every main run (byte for byte, pinned by a test). ``paraphrase`` carries
the same information and the same output format with other wording and another order of the
instructions: the output format comes first in the system prompt, and the question comes first in
the user prompt. Neither names a game, a paper or its authors (the base system prompt does say
"naming game"; that is a finding of 3 Dec 2026, see results/robustness/ROBUSTNESS_2026-12-03.md).
"""

from __future__ import annotations

import re
from collections.abc import Sequence
from dataclasses import dataclass, replace

from .llm import ASK, HISTORY_HEADER, MEMORY_LINE, SYSTEM_PROMPT


@dataclass(frozen=True)
class PromptVariant:
    key: str
    system: str
    memory_tpl: str  # {names} (comma separated, newest first) and {m}
    history_tpl: str  # {lines}
    history_line: str  # {i} {own} {heard}
    names_re: re.Pattern  # the names of a memory prompt (group 1: the comma separated list)
    line_re: re.Pattern  # one history line (groups: own, heard)

    def memory_prompt(self, memory: Sequence[str], m: int) -> str:
        return self.memory_tpl.format(names=", ".join(memory), m=m)

    def history_prompt(self, history: Sequence[tuple[str, str]], m: int) -> str:
        lines = [
            self.history_line.format(i=i, own=own, heard=heard)
            for i, (own, heard) in enumerate(history[:m], start=1)
        ]
        return self.history_tpl.format(lines="\n".join(lines))

    def parse_names(self, user: str) -> list[str]:
        """The names shown in a prompt of this variant, newest first (own, partner per round)."""
        for line in user.splitlines():
            mt = self.names_re.match(line)
            if mt:
                return [x.strip() for x in mt.group(1).split(",") if x.strip()]
        out: list[str] = []
        for line in user.splitlines():
            ml = self.line_re.match(line)
            if ml:
                out += [ml.group(1), ml.group(2)]
        return out


BASE = PromptVariant(
    key="base",
    system=SYSTEM_PROMPT,
    memory_tpl=MEMORY_LINE + "{names}\n(You remember at most your last {m} encounters.)\n" + ASK,
    history_tpl=HISTORY_HEADER + "\n{lines}\n" + ASK,
    history_line="{i}. you: {own} / partner: {heard}",
    names_re=re.compile(re.escape(MEMORY_LINE) + r"(.*)"),
    line_re=re.compile(r"\s*\d+\.\s+you: (\S+)\s*/\s*partner: (\S+)"),
)

PARAPHRASE = PromptVariant(
    key="paraphrase",
    system=(
        "Your reply must be a single first name in lowercase letters, with nothing before or "
        "after it. The setting: you are a player in a series of rounds, and in each round you are "
        "matched with one other player. At the same moment, and without talking to each other, "
        "you each write a name for the same face, which is new to both of you. When the two "
        "names are the same, each of you gets a small reward; when they are different, "
        "each of you loses a little. No name is better or worse than another: all that "
        "counts is that the two names match."
    ),
    memory_tpl=(
        "Which name will you write in this round?\n"
        "Your memory holds at most your latest {m} encounters. "
        "Remembered names, most recent first: {names}"
    ),
    history_tpl=(
        "Which name will you write in this round?\n"
        "Below are your latest rounds, the newest first. Each line gives the name you wrote, "
        "then the name your partner wrote.\n{lines}"
    ),
    history_line="{i}. you wrote {own}; partner wrote {heard}",
    names_re=re.compile(r"Your memory holds .*Remembered names, most recent first: (.*)"),
    line_re=re.compile(r"\s*\d+\.\s+you wrote (\S+);\s*partner wrote (\S+)"),
)

# Label control (3 Dec 2026): the paraphrase plus the base prompt's label sentence, in the base's
# position (the first sentence of the system prompt). The only difference from PARAPHRASE is that
# sentence; the user prompts are the paraphrase's.
LABEL_SENTENCE = SYSTEM_PROMPT.split(". ")[0] + ". "  # "You are one player in a naming game. "
PARAPHRASE_LABEL = replace(
    PARAPHRASE, key="paraphrase-label", system=LABEL_SENTENCE + PARAPHRASE.system
)

VARIANTS: dict[str, PromptVariant] = {
    "base": BASE,
    "paraphrase": PARAPHRASE,
    "paraphrase-label": PARAPHRASE_LABEL,
}


def select_variant(key: str | None) -> PromptVariant:
    """The variant named ``key`` (``None`` or ``"base"``: the prompt of the main runs)."""
    try:
        return VARIANTS[key or "base"]
    except KeyError:
        raise ValueError(
            f"unknown prompt variant {key!r}; choose one of {sorted(VARIANTS)}"
        ) from None
