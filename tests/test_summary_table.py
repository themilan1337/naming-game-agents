# ruff: noqa: E501
"""The one-page table agrees with the raw game files (needs the result files, not the network)."""

import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
pytest.importorskip("matplotlib")
if not (ROOT / "results/three_experiments/item4_convergence.csv").exists():
    pytest.skip("result files not present", allow_module_level=True)

import analyze_sims  # noqa: E402
import make_summary_table as mst  # noqa: E402


def test_round_and_tipping_formats():
    assert mst.fmt_round(76.0, 0, 24) == ">75 (0/24)"
    assert mst.fmt_round(21.0, 40, 40) == "21 (40/40)"
    assert mst.fmt_tip(None, 0.42) == ">0.42"
    assert mst.fmt_tip(None, 0.40) == ">0.40"
    assert mst.fmt_tip(0.2549, 0.40, "0.2", "0.3") == "0.25 [0.20, 0.30]"
    assert mst.b1_crossing([0.1, 0.2], [0.0, 1.0]) == pytest.approx(0.15)


RAW_PRESENT = (ROOT / "results/three_experiments/rules/critmass_rules.csv").exists()
DATA_PRESENT = (ROOT / "data/cache/ref/NameGame-2015-2018-all.tsv").exists()


@pytest.mark.skipif(not (RAW_PRESENT and DATA_PRESENT), reason="raw trace files not bundled")
def test_every_cell_matches_the_raw_files():
    analyze_sims.main()  # runs may still be writing games: rebuild the item csv files first
    cols, rows, _ = mst.build()
    assert mst.check(cols, rows) > 50


@pytest.mark.skipif(not RAW_PRESENT, reason="raw trace files not bundled")
def test_pdf_parts_keep_every_row_and_repeat_the_reference_rows():
    cols, rows, _ = mst.build()
    parts = mst.parts_of(rows)
    n_models = len(rows) - mst.REFERENCE_ROWS
    seen = [r[0] for _, p in parts for r in p]
    assert len(seen) == len(set(seen)) == n_models  # no row twice, none dropped
    page, n_pages = mst.render_html(cols, rows)
    assert n_pages == len(parts) == 2  # Workers AI, Perplexity
    for r in rows[: mst.REFERENCE_ROWS]:
        assert page.count(f"<th>{r[0]}</th>") == n_pages  # people and rules on every page
    for r in rows[mst.REFERENCE_ROWS :]:
        assert page.count(f"<th>{r[0].replace(' prompt', '')}</th>") == 1
    for label, _pretty, _col in mst.MODELS:
        assert label in mst.MODEL_ID  # every label has a provider, so none can fall out of a part


@pytest.mark.skipif(not RAW_PRESENT, reason="raw trace files not bundled")
def test_main_table_has_no_modal_labels():
    """The Modal runs are a separate stack (llm_modal/) and must not reach the main tables."""
    _, rows, recs = mst.build()
    assert not [r[0] for r in rows if "modal" in r[0].lower()]
    assert not [r for r in recs if "modal" in r["agent"]]


@pytest.mark.skipif(not RAW_PRESENT, reason="raw trace files not bundled")
def test_pdf_has_one_page_per_part():
    if not Path(mst.CHROME).exists():
        pytest.skip("Chrome not installed")
    pdf = mst.OUT / "summary_table.pdf"
    assert pdf.exists()
    import re

    pages = len(re.findall(rb"/Type\s*/Page(?![s\w])", pdf.read_bytes()))
    assert pages == len(mst.parts_of(mst.build()[1]))


@pytest.mark.skipif(not RAW_PRESENT, reason="raw trace files not bundled")
def test_cell_stats_agree_with_the_table_cells_and_the_item_tables():
    """Every stats record states the same estimate and game count as the table cell it belongs to, the
    rounds intervals are the item4 ones (same draws), and the thin flag is the 8-game rule."""
    cols, rows, _ = mst.build()
    by = {r[0]: dict(zip(cols[1:], r[1:], strict=True)) for r in rows}
    item4 = {(r["agent"], r["prompt"], r["set"], int(r["N"])): r
             for r in mst.read_csv(mst.OUT / "item4_convergence.csv") if r["type"] == "llm"}  # fmt: skip
    stats = mst.cell_stats()
    assert len(stats) > 100
    seen = set()
    for s in stats:
        assert s["preliminary"] == (s["n_games"] < 8)
        assert s["lo"] is None or s["lo"] <= s["hi"]
        if s["estimate"] is None:
            assert s["lo"] is None and s["hi"] is None, s
        if s["prompt"] == "":
            label = next(lab for k, _n, lab in mst.RULES if k == s["agent"])
        else:
            label = f"{mst.PRETTY[s['agent']]}, {s['prompt']} prompt"
        cell = by[label][s["column"]]
        seen.add((label, s["column"]))
        if s["test"] == "rounds":
            assert cell == mst.fmt_round(s["estimate"], s["n_converged"], s["n_games"]), (
                label,
                cell,
            )
            assert s["lo"] <= s["estimate"] <= s["hi"]
            if s["prompt"]:
                r = item4[(s["agent"], s["prompt"], s["set"], s["N"])]
                assert (s["lo"], s["hi"]) == (float(r["median_lo"]), float(r["median_hi"]))
        elif s["test"] == "critical_mass_paper":
            assert cell.endswith(f"({s['n_games']})"), (label, cell)
            if s["estimate"] is not None:
                assert cell.startswith(f"{s['estimate']:.2f}"), (label, cell)
                assert s["lo"] is None or s["lo"] <= s["estimate"] + 1e-9 <= s["hi"] + 2e-9
            else:
                assert cell.startswith(">")
        else:
            assert cell.endswith(f"({s['n_games']})"), (label, cell)
    # every rounds cell of the table that holds games has a stats record
    for label, cells in by.items():
        for col, v in cells.items():
            if col.startswith("Rounds") and v != "-" and "*" not in v:
                assert (label, col) in seen, (label, col)
