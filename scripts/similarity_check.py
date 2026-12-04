"""Line and token similarity between this package and upstream files (not committed).

Usage (from yang-naming-game/):
    python scripts/similarity_check.py UPSTREAM.py [UPSTREAM2.py ...] [--ours OURS.py ...]

The upstream files (GPL-3.0, https://github.com/scaplan/name-game) are fetched by the caller and
stay uncommitted. Both sides are parsed with ``ast``, docstrings are dropped, and the code is
re-printed with ``ast.unparse`` (so comments and blank lines vanish and layout is normalised).
Printed per pair: number of lines on each side, ``difflib.SequenceMatcher`` ratio over lines
(autojunk off), ratio over Python tokens, and the lines both sides share. A ratio measures copied
text only. It cannot show shared logic that was written differently.
"""

from __future__ import annotations

import argparse
import ast
import difflib
import io
import tokenize
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OURS = ["agents.py", "sim.py", "experiments.py", "networks.py", "empirical.py"]
_SKIP = {tokenize.NEWLINE, tokenize.NL, tokenize.INDENT, tokenize.DEDENT, tokenize.ENDMARKER}


def normalized_source(path: Path) -> str:
    """Source with docstrings dropped, re-printed by ast.unparse (no comments, no blank lines)."""
    tree = ast.parse(path.read_text())
    for node in ast.walk(tree):
        if isinstance(node, ast.Module | ast.ClassDef | ast.FunctionDef | ast.AsyncFunctionDef):
            body = node.body
            first = body[0] if body else None
            if (
                isinstance(first, ast.Expr)
                and isinstance(first.value, ast.Constant)
                and isinstance(first.value.value, str)
            ):
                node.body = body[1:] or [ast.Pass()]
    return ast.unparse(tree)


def lines_of(src: str) -> list[str]:
    return [ln.strip() for ln in src.splitlines() if ln.strip()]


def tokens_of(src: str) -> list[str]:
    toks = tokenize.generate_tokens(io.StringIO(src).readline)
    return [t.string for t in toks if t.type not in _SKIP and t.type != tokenize.COMMENT]


def ratio(a: list[str], b: list[str]) -> float:
    return difflib.SequenceMatcher(None, a, b, autojunk=False).ratio()


def shared_lines(a: list[str], b: list[str]) -> list[str]:
    sm = difflib.SequenceMatcher(None, a, b, autojunk=False)
    out: set[str] = set()
    for blk in sm.get_matching_blocks():
        out.update(a[blk.a : blk.a + blk.size])
    return sorted(out)


def compare(upstream: Path, ours: Path) -> dict:
    us, os_ = normalized_source(upstream), normalized_source(ours)
    ul, ol = lines_of(us), lines_of(os_)
    return {
        "upstream": upstream.name,
        "ours": ours.name,
        "upstream_lines": len(ul),
        "our_lines": len(ol),
        "line_ratio": ratio(ul, ol),
        "token_ratio": ratio(tokens_of(us), tokens_of(os_)),
        "shared": shared_lines(ul, ol),
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("upstream", nargs="+", type=Path, help="upstream .py files")
    ap.add_argument("--ours", nargs="+", type=Path, default=None, help="our .py files")
    args = ap.parse_args(argv)
    ours = args.ours or [ROOT / "src" / "namegame" / n for n in DEFAULT_OURS]
    for up in args.upstream:
        for o in ours:
            r = compare(up, o)
            print(
                f"{r['upstream']} vs {r['ours']}: lines {r['upstream_lines']}/{r['our_lines']} "
                f"line_ratio {r['line_ratio']:.3f} token_ratio {r['token_ratio']:.3f} "
                f"shared {r['shared']}"
            )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
