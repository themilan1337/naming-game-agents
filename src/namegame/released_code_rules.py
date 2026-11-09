"""Rule taken from the authors' released code, kept apart on purpose.

Licence note: the upstream repository https://github.com/scaplan/name-game (commit
d8acbd7e2555623cf29033fbd59ba96389461413) is GPL-3.0. This module implements one rule that the
paper does not state: a replayed optimizing player counts as "deterministic" unless the two newest
distinct names in memory have equal counts. It was written after reading the upstream function
``check_unique_plurality_item``; the logic is the same. It is distributed under GPL-3.0 with the
rest of this repository. Only with this test does replay of the human data reproduce the published
75.2% and 59.1% (Fig. 3C); the paper's own sentence ("excluding ties") gives 74.8% and 57.8%.

It is kept in its own module so that it can be inspected or removed independently. It only matters
when replaying human data (``OptimizingAgent.predicted_name`` with ``tie_break="recent"``);
simulations never call it.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Sequence


def newest_two_names_rule(memory: Sequence[str]) -> str | None:
    """Prediction of an optimizing player whose ties go to the newest name.

    ``memory`` lists the newest entry first. Returns the most frequent name (the newest of the
    tied ones), or None when the two newest distinct names have equal counts. A tie between older
    names does not count as a tie here.
    """
    counts = Counter(memory)  # first-seen order = newest entry first
    if not counts:
        return None
    items = list(counts.items())
    if len(items) == 1 or items[0][1] != items[1][1]:
        return counts.most_common()[0][0]
    return None
