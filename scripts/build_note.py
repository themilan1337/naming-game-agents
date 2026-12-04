"""Build the one-page note PDF from NOTE.md (pandoc to HTML, headless Chrome to PDF).

Usage (from yang-naming-game/): uv run python scripts/build_note.py
Needs pandoc 3.x (macOS: brew install pandoc) and Chrome or Chromium (set CHROME to override).
Writes results/note/NOTE.pdf and prints a warning while the note still has {GITHUB_LINK} or
[PLACEHOLDER (rebuild after filling them in). Exits 1 and prints "pages: N" if N is not 1.
Set PANDOC=<path> if pandoc is not on PATH.
"""

from __future__ import annotations

import os
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CHROME_CANDIDATES = [
    "/opt/pw-browsers/chromium-1194/chrome-linux/chrome",
    "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome",
    "/usr/bin/google-chrome",
    "/usr/bin/chromium",
    "/usr/bin/chromium-browser",
]


def find_chrome() -> str:
    env = os.environ.get("CHROME")
    if env and Path(env).exists():
        return env
    for c in CHROME_CANDIDATES:
        if Path(c).exists():
            return c
    raise RuntimeError(
        "Chrome not found. Set CHROME=<path>. Looked for: " + ", ".join(CHROME_CANDIDATES)
    )


def count_pages(data: bytes) -> int:
    """Count page objects (/Type /Page), not the /Type /Pages tree node."""
    return len(re.findall(rb"/Type\s*/Page(?![s\w])", data))


def main() -> int:
    pandoc = os.environ.get("PANDOC") or shutil.which("pandoc")
    if not pandoc:
        print("pandoc not found (macOS: brew install pandoc)")
        return 2
    ver = subprocess.run([pandoc, "--version"], capture_output=True, text=True).stdout
    if not ver.startswith("pandoc 3"):
        print("pandoc 3.x needed, found: " + ver.splitlines()[0])
        return 2
    try:
        chrome = find_chrome()
    except RuntimeError as e:
        print(e)
        return 2
    note = ROOT / "NOTE.md"
    text = note.read_text()
    if "{GITHUB_LINK}" in text or "[PLACEHOLDER" in text:
        print("warning: NOTE.md still has {GITHUB_LINK} or [PLACEHOLDER; do not send this PDF yet")
    out_dir = ROOT / "results" / "note"
    out_dir.mkdir(parents=True, exist_ok=True)
    pdf = out_dir / "NOTE.pdf"
    with tempfile.TemporaryDirectory() as tmp:
        html = Path(tmp) / "note.html"
        subprocess.run(
            [
                pandoc,
                str(note),
                "--standalone",
                "--metadata",
                "pagetitle=Naming game note",
                "--embed-resources",
                f"--resource-path={ROOT}",
                "--css",
                str(ROOT / "scripts" / "note.css"),
                "-o",
                str(html),
            ],
            check=True,
            cwd=ROOT,
        )
        subprocess.run(
            [
                chrome,
                "--headless",
                "--no-sandbox",
                "--disable-gpu",
                f"--print-to-pdf={pdf}",
                "--no-pdf-header-footer",
                f"file://{html}",
            ],
            check=True,
            capture_output=True,
        )
    print(f"wrote {pdf.relative_to(ROOT)}")
    return check_pdf(pdf)


def check_pdf(pdf: Path) -> int:
    """Print the page count of ``pdf``; return 0 for exactly one page, else 1."""
    pages = count_pages(pdf.read_bytes())
    print(f"pages: {pages}")
    return 0 if pages == 1 else 1


if __name__ == "__main__":
    sys.exit(main())
