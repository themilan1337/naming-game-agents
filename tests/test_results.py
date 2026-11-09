"""The committed reproduction results."""

import csv
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def test_repro_empirical_csv_present_and_valid():
    rows = list(csv.DictReader((ROOT / "results/repro_empirical_accuracy.csv").open()))
    last = rows[-1]
    assert last["model"] == "human" and last["hits"] == "394" and last["n"] == "1343"
