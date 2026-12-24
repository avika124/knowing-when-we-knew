"""The README and its charts show the same numbers as the results tables."""

import re
import sys
from pathlib import Path

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

from readme_figures import OUT, TABLES, build, leads_over_bcpnn, page_cases, record  # noqa: E402

README = (ROOT / "README.md").read_text()
CASES = page_cases()["cases"]


def test_charts_are_up_to_date():
    drawn = build()
    assert {p.name for p in OUT.glob("*.svg")} == set(drawn)
    for name, content in drawn.items():
        assert (OUT / name).read_text() == content, name


def test_every_chart_is_shown_in_both_themes():
    linked = re.findall(r'(?:srcset|src)="docs/figures/([^"]+)"', README)
    assert sorted(linked) == sorted(build())


def test_local_links_exist():
    for target in re.findall(r"\]\(([^)#]+)\)", README):
        assert target.startswith("http") or (ROOT / target).exists(), target


def test_lead_over_bcpnn():
    rows = leads_over_bcpnn(CASES)
    first = [r for r in rows if r["gap"] > 0]
    tied, later = sum(r["gap"] == 0 for r in rows), sum(r["gap"] < 0 for r in rows)
    assert (f"first in {len(first)} of the {len(rows)} cases where both alarm, "
            f"tied in {tied} and later in {later}") in README
    short, early = sum(r["gap"] <= 3 for r in first), sum(r["before_fda"] for r in first)
    assert f"{short} of the {len(first)} are three months or less" in README
    assert f"in {early} of the {len(first)} the HMM also alarmed before the FDA acted" in README
    table = pd.read_csv(TABLES / "older_tests.csv")
    row = table[(table["settings"] == "walk-forward") & (table["cases"] == "together")
                & (table["rival"] == "BCPNN") & (table["allowed_false_alarms"] == 11)].iloc[0]
    assert (row["earlier"], row["tied"], row["later"]) == (len(first), tied, later)
    assert round(row["median_gap_months"]) == 1


def test_alarms_on_when_the_fda_acted():
    def on(method):
        last = [(int(c["acted"][:4]) - 2004) * 12 + int(c["acted"][5:7]) - 2 for c in CASES]
        return sum(any(a <= m <= b for a, b in c["alarms"][method]) for c, m in zip(CASES, last))

    hmm, bcpnn, prr, gps = (on(m) for m in range(4))
    assert bcpnn == gps
    assert (f"in {hmm} of the {len(CASES)} cases. PRR's was also on in {prr}, "
            f"and BCPNN's and GPS's in {bcpnn},") in README
    assert f"In {sum(c['first'][0] is None for c in CASES)} cases the HMM never alarms" in README


@pytest.mark.parametrize("effect, rise", [(5.0, 4), (10.0, 9)])
def test_planted_signals(effect, rise):
    table = pd.read_csv(TABLES / "injection.csv").set_index(["effect", "method"])["detected"]
    hmm, bcpnn = table[effect, "HMM (Baum-Welch, level)"], table[effect, "BCPNN"]
    assert f"For a rise of {rise} the HMM finds {hmm:.0%} and BCPNN {bcpnn:.0%}." in README


def test_scoreboard_text_matches_the_chart():
    alt = re.search(r'alt="(Cases where the HMM was first[^"]+)"', README).group(1)
    shown = [tuple(map(int, t)) for t in re.findall(r"(\d+), (\d+) and (\d+)", alt)]
    assert shown == [counts for _, rows in record() for _, counts in rows]
