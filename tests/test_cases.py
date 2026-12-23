"""The case lists added after the paper follow the rules in their plans."""

import csv
import json
from pathlib import Path

import pandas as pd
import pytest

from kwwk.experiment import cases_for
from kwwk.reference import load_events

ROOT = Path(__file__).resolve().parents[1]
REFERENCE = ROOT / "data" / "reference"
LISTS = {"cases_fresh.json": (11, "2020-01-01", "fresh_monthly.csv"),
         "cases_older.json": (25, "2005-01-01", "older_monthly.csv")}


def read(name):
    return json.loads((REFERENCE / name).read_text())


@pytest.mark.parametrize("name", LISTS)
def test_new_cases_follow_the_rule(name):
    size, first, counts = LISTS[name]
    cases, events = read(name), load_events()
    assert len(cases) == size
    assert all(c["approval_year"] >= 2004 and c["action_date"] >= first for c in cases)
    assert {c["event"] for c in cases} <= set(events)
    assert pd.read_csv(ROOT / "data" / "processed" / counts)["pair_id"].nunique() == size


def test_no_pair_is_used_twice():
    pairs = [(c["drug"], c["event"]) for c in cases_for()]
    pairs += [(c["drug"], c["event"]) for name in LISTS for c in read(name)]
    assert len(pairs) == len(set(pairs)) == 40 + 11 + 25


def test_every_older_case_is_in_the_screening_table():
    with open(REFERENCE / "older_screening.csv") as f:
        kept = {row["announced"] for row in csv.DictReader(f) if row["decision"] == "in"}
    assert {c["announced"] for c in read("cases_older.json")} <= kept
