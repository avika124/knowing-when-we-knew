"""The web page shows the same numbers as the results tables."""

import json
import sys
from pathlib import Path

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

from build_page import build  # noqa: E402

TABLES = ROOT / "results" / "tables"
PAGE = json.loads((ROOT / "results" / "page_cases.json").read_text())
METHODS = ["HMM (Baum-Welch, level)", "BCPNN", "PRR", "GPS"]


def test_page_is_built_from_the_exported_cases():
    assert (ROOT / "docs" / "index.html").read_text() == build()


def test_first_alarms_match_the_tables():
    tables = pd.concat([pd.read_csv(TABLES / name) for name in ("speed_pairs.csv", "older_pairs.csv")])
    tables = tables[tables["settings"] == "walk-forward"].set_index(["pair_id", "method"])
    for case in PAGE["cases"]:
        for method, first, runs in zip(METHODS, case["first"], case["alarms"]):
            expected = tables.loc[(case["id"], method), "first_alarm"]
            assert (None if pd.isna(expected) else expected) == (
                None if first is None else PAGE["months"][first])
            assert (runs[0][0] if runs else None) == first


@pytest.mark.parametrize("name, table, group", [
    ("original", "speed_tests.csv", None), ("new", "older_tests.csv", "new")])
@pytest.mark.parametrize("rival", [1, 2])
def test_scores_match_the_tables(name, table, group, rival):
    rows = pd.read_csv(TABLES / table)
    rows = rows[(rows["settings"] == "walk-forward") & (rows["rival"] == METHODS[rival])
                & (rows["allowed_false_alarms"] == 11)]
    if group:
        rows = rows[rows["cases"] == group]
    pairs = [(c["first"][0], c["first"][rival]) for c in PAGE["cases"] if c["set"] == name]
    pairs = [(a, b) for a, b in pairs if a is not None and b is not None]
    assert (sum(a < b for a, b in pairs), sum(a == b for a, b in pairs),
            sum(a > b for a, b in pairs)) == tuple(rows.iloc[0][["earlier", "tied", "later"]])


def test_alarms_on_when_the_fda_acted():
    counts = []
    for m in (0, 1):
        on = 0
        for case in PAGE["cases"]:
            year, month = int(case["acted"][:4]), int(case["acted"][5:7])
            last = (year - 2004) * 12 + month - 2
            on += any(a <= last <= b for a, b in case["alarms"][m])
        counts.append(on)
    text = (ROOT / "web" / "template.html").read_text()
    assert f"in {counts[0]} of the {len(PAGE['cases'])} cases and BCPNN in {counts[1]}," in text
