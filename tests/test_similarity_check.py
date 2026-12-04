"""scripts/similarity_check.py on tiny fixture files."""

import importlib.util
from pathlib import Path

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "similarity_check.py"
spec = importlib.util.spec_from_file_location("similarity_check", SCRIPT)
sc = importlib.util.module_from_spec(spec)
spec.loader.exec_module(sc)

A = '''"""Doc A."""
import random


def pick(xs):
    """Pick one."""
    # a comment
    total = 0
    for x in xs:
        total += x
    return random.choice(xs), total
'''
B = '''"""A different docstring."""
import random


def pick(xs):
    total = 0
    for x in xs:
        total += x
    return random.choice(xs), total
'''
C = """import json


class Foo:
    def bar(self, s):
        return json.dumps({"k": s})
"""


def write(tmp_path, name, text):
    p = tmp_path / name
    p.write_text(text)
    return p


def test_docstrings_and_comments_do_not_matter(tmp_path):
    r = sc.compare(write(tmp_path, "a.py", A), write(tmp_path, "b.py", B))
    assert r["line_ratio"] == 1.0 and r["token_ratio"] == 1.0


def test_unrelated_files_score_low_and_share_nothing(tmp_path):
    r = sc.compare(write(tmp_path, "a.py", A), write(tmp_path, "c.py", C))
    assert r["line_ratio"] < 0.1 and r["token_ratio"] < 0.3
    assert r["shared"] == []


def test_shared_lines_are_reported(tmp_path):
    d = "import random\nimport sys\n\nx = 1\n"
    e = "import random\nimport os\n\ny = 2\n"
    r = sc.compare(write(tmp_path, "d.py", d), write(tmp_path, "e.py", e))
    assert r["shared"] == ["import random"]
    assert 0 < r["line_ratio"] < 0.5


def test_main_prints_one_line_per_pair(tmp_path, capsys):
    a, c = write(tmp_path, "a.py", A), write(tmp_path, "c.py", C)
    assert sc.main([str(a), "--ours", str(c), str(a)]) == 0
    out = capsys.readouterr().out.strip().splitlines()
    assert len(out) == 2 and "line_ratio 1.000" in out[1]
