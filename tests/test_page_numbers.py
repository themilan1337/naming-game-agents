# ruff: noqa: E501
"""The page's numbers come from summary_table.json: stale or hand-typed numbers fail here."""

import importlib.util
import json
import re
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
PAGE = ROOT / "open-models-page"
TABLE = ROOT / "results/three_experiments/summary_table.json"

spec = importlib.util.spec_from_file_location("page_claims", ROOT / "scripts/page_claims.py")
page_claims = importlib.util.module_from_spec(spec)
spec.loader.exec_module(page_claims)

# Integers that may be typed into the prose, with where each comes from. Every other integer must be a
# {claims.x} expression; every decimal must appear in the table or in ALLOWED_DECIMALS.
ALLOWED_INTS = {
    "1", "2", "3", "4", "5", "6", "7",  # panel numbers, "5 / 6 / 7 slots", "three sizes", "four rule agents"
    "8", "9",  # M = 8 to 20 in Fig. 3A; preliminary threshold (8 games); 9 of 10 Gemini probe replies
    "10",  # 10 k points in critical mass; 10 probe replies per model
    "12",  # names in memory, seed rounds, table columns
    "14",  # fallback share "1 to 14 percent" for Sonnet (table footnote, QA_2026-12-02.md section 6)
    "16", "17", "18",  # 18 learners in the 2018 design; model counts are computed
    "20", "25", "30",  # the human range of the authors' Fig. 4 (20 to 30 rounds, 20 to 25 percent)
    "24", "48", "96", "40", "75", "76",  # network sizes, rounds of a critical-mass game, the cut-off
    "95",  # 95 percent intervals
    "1,000", "2,000", "5,000",  # 1,000 and 2,000 bootstrap resamples and replay sample; 5,000-prompt Sonnet replay subset
    "2015", "2018", "2026",  # game sets, paper year
    "13",  # round 13 on (table footnote)
    "123",  # PNAS volume 123
    "0",  # "0 to ..." in code
}  # fmt: skip
ALLOWED_DECIMALS = {
    "0.01", "0.02",  # tipping-fraction shift (~0.01 to 0.02); window "within 0.02" of the threshold agent
    "0.03", "0.05", "0.10", "0.15", "0.2", "0.25", "0.30", "0.40", "0.5",  # fallback share; tolerance bands; 2018 top share; temperature 0.5
}  # fmt: skip


def app_prose() -> str:
    src = (PAGE / "src/App.tsx").read_text()
    src = re.sub(r"^import .*$", "", src, flags=re.M)
    src = re.sub(r"//.*$", "", src, flags=re.M)
    src = re.sub(r'className=("[^"]*"|\{[^}]*\})', "", src)
    src = re.sub(
        r"\b(?:key|src|href|alt|aria-label|aria-labelledby|id|regionLabel|source|n)=\{?[^\s>]*",
        "",
        src,
    )
    src = re.sub(r"[A-Za-z]+\.[a-z_]+\d*[a-z_]*\b", "", src)  # object paths: claims.x, summary.rows
    src = re.sub(r"\w+\[\d+\]", "", src)  # rows[0], c.sonnet[0]
    src = re.sub(r"\[\d(?:, ?\d)*\]", "", src)
    return src


def test_claims_json_is_the_table_recomputed():
    table = json.loads(TABLE.read_text())
    if not (ROOT / "results/three_experiments/llm").exists():
        pytest.skip("raw game files missing")
    assert json.loads((PAGE / "src/claims.json").read_text()) == page_claims.compute(table), (
        "claims.json is stale: run uv run python scripts/page_claims.py"
    )


def test_page_copies_of_the_table_and_appendix_are_the_results_files():
    assert (PAGE / "src/summary_table.json").read_text() == TABLE.read_text()
    appendix = ROOT / "results/three_experiments/appendix_modal.json"
    assert (PAGE / "src/appendix_modal.json").read_text() == appendix.read_text()


def test_prose_has_no_hand_typed_number_that_is_not_listed():
    text = app_prose()
    table_text = TABLE.read_text()
    bad = []
    for tok in re.findall(r"(?<![\w.#-])\d[\d,]*(?:\.\d+)?(?![\w-])", text):
        tok = tok.rstrip(",")
        if "." in tok:
            if tok not in ALLOWED_DECIMALS and tok not in table_text:
                bad.append(tok)
        elif tok not in ALLOWED_INTS:
            bad.append(tok)
    assert not bad, (
        f"numbers typed into App.tsx that are neither computed nor listed: {sorted(set(bad))}"
    )


def test_built_page_carries_the_current_claims():
    assets = list((PAGE / "dist/assets").glob("*.js"))
    if not assets:
        pytest.skip("page not built")
    bundle = "".join(p.read_text() for p in assets)
    claims = json.loads((PAGE / "src/claims.json").read_text())
    assert f"memory_converge_everywhere:{claims['memory_converge_everywhere']}" in bundle.replace(
        '"', ""
    )
    assert "Language models in the naming game" in bundle


def test_page_has_no_stale_27_nov_text():
    text = (PAGE / "src/App.tsx").read_text()
    for gone in ["Four open models", "still going", "were still playing", "Not finished"]:
        assert gone not in text, gone
