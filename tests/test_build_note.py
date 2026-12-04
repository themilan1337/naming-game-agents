import importlib.util
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "build_note.py"
spec = importlib.util.spec_from_file_location("build_note", SCRIPT)
build_note = importlib.util.module_from_spec(spec)
spec.loader.exec_module(build_note)


def test_count_pages_counts_page_objects_not_the_pages_tree():
    data = (
        b"1 0 obj << /Type /Pages /Kids [2 0 R 3 0 R] >> "
        b"2 0 obj << /Type /Page >> 3 0 obj << /Type/Page >>"
    )
    assert build_note.count_pages(data) == 2


def test_find_chrome_knows_linux_and_macos_paths(monkeypatch, tmp_path):
    monkeypatch.delenv("CHROME", raising=False)
    monkeypatch.setattr(
        build_note,
        "CHROME_CANDIDATES",
        [
            "/opt/pw-browsers/chromium-1194/chrome-linux/chrome-missing",
            "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome-missing",
        ],
    )
    with pytest.raises(RuntimeError) as e:
        build_note.find_chrome()
    assert "/opt/pw-browsers/chromium-1194/chrome-linux/chrome" in str(e.value)
    assert "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome" in str(e.value)
    fake = tmp_path / "chrome"
    fake.write_text("x")
    monkeypatch.setenv("CHROME", str(fake))
    assert build_note.find_chrome() == str(fake)


def test_default_candidates_include_both_platforms():
    c = " ".join(build_note.CHROME_CANDIDATES)
    assert "chrome-linux/chrome" in c and "Google Chrome.app" in c


def test_check_pdf_exit_code_is_one_unless_exactly_one_page(tmp_path, capsys):
    one = tmp_path / "one.pdf"
    one.write_bytes(b"2 0 obj << /Type /Page >>")
    two = tmp_path / "two.pdf"
    two.write_bytes(
        b"1 0 obj << /Type /Pages >> 2 0 obj << /Type /Page >> 3 0 obj << /Type /Page >>"
    )
    assert build_note.check_pdf(one) == 0
    assert build_note.check_pdf(two) == 1
    assert "pages: 2" in capsys.readouterr().out
