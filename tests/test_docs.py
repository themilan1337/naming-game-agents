"""Text and hygiene checks over the public repository documents."""

import csv
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
README = (ROOT / "README.md").read_text()
NOTE = (ROOT / "NOTE.md").read_text()

AI_CREDIT = re.compile(
    r"coding agent|written (with|by) an? (AI|agent|language model)|AI-assist|AI assist|agent draft"
    r"|drafted by an? (AI|agent)|generated (by|with) (an? )?(AI|Claude|ChatGPT|Codex|Copilot)"
    r"|(built|written|made) with (Claude|ChatGPT|Codex|Copilot|Cursor)|AI[- ]use statement",
    re.I,
)


def test_public_docs_have_no_ai_credit():
    for name in [
        "NOTE.md",
        "README.md",
        "paper/paper.template.md",
        "paper/paper.md",
        "open-models-page/src/App.tsx",
    ]:
        path = ROOT / name
        if path.exists():
            assert not AI_CREDIT.search(path.read_text()), name


def test_note_has_no_draft_comment_or_placeholders():
    assert not NOTE.startswith("<!--")
    assert "{GITHUB_LINK}" not in NOTE
    assert "STUB" not in NOTE
    assert "Claude Sonnet 5.5" in NOTE
    assert NOTE.count("?") <= 1


def test_repro_empirical_csv_present_and_valid():
    rows = list(csv.DictReader((ROOT / "results/repro_empirical_accuracy.csv").open()))
    last = rows[-1]
    assert last["model"] == "human" and last["hits"] == "394" and last["n"] == "1343"


def test_no_local_paths_in_public_docs():
    for name in ["README.md", "NOTE.md", "paper/paper.template.md", "paper/paper.md"]:
        path = ROOT / name
        if path.exists():
            text = path.read_text()
            for bad in ["/Users/", "gorislavetsmilan", "mukhcamille", "OWNER_TODO"]:
                assert bad not in text, f"{bad} found in {name}"
