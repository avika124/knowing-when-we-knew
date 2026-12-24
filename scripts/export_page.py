"""Export what the web page shows: every case in the walk-forward replay.

Uses the scores and thresholds of run_older.py at 11 false alarms, so the page
and the results tables cannot disagree.  build_page.py puts the file this
writes into the page.

    python scripts/export_page.py
"""

from __future__ import annotations

import json
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from run_older import load_everything  # noqa: E402
from run_speed import (  # noqa: E402
    BURN_IN, HMM_LEVEL, PRIMARY, RIVALS, TABLES, data, sweep, walk_forward,
)

from kwwk import speed  # noqa: E402
from kwwk.experiment import cases_for  # noqa: E402
from kwwk.reference import load_events  # noqa: E402


def runs(flags):
    """[start, end] month indices of every unbroken run of True."""
    edges = np.flatnonzero(np.diff(np.concatenate([[0], np.asarray(flags, dtype=int), [0]])))
    return [[int(a) + BURN_IN, int(b) - 1 + BURN_IN] for a, b in edges.reshape(-1, 2)]


def main():
    warnings.filterwarnings("ignore", category=RuntimeWarning)
    counts, controls, original, new = load_everything()
    cases, events = original + new, load_events()
    settings = pd.read_csv(TABLES / "prospective_settings.csv").set_index("period")
    scores = walk_forward(counts, {c["drug"] for c in cases_for()}, settings)
    labels = json.loads((ROOT / "data" / "reference" / "events.json").read_text())
    assert set(labels) == set(events)

    in_alarm, first, leads = {}, {}, {}
    for method in (HMM_LEVEL,) + RIVALS:
        result = sweep(scores[method], controls, cases)
        row = speed.target_for(result["controls"] >= 0, PRIMARY)
        in_alarm[method] = result["held"] >= result["thresholds"][row]
        first[method], leads[method] = result["first"][row], result["leads"][row]

    out = []
    for i, case in enumerate(cases):
        j = data["scored"].index(case["pair_id"])
        _, reports, expected = data["seqs"][case["pair_id"]][:3]
        out.append({
            "id": case["pair_id"], "drug": case["drug"], "brand": case["brand"],
            "event": labels[case["event"]]["label"], "acted": case["action_date"],
            "action": case["action"], "set": "original" if i < len(original) else "new",
            "reports": [int(x) for x in reports], "expected": [round(float(x), 2) for x in expected],
            "alarms": [runs(in_alarm[m][j]) for m in in_alarm],
            "first": [int(f[j]) + BURN_IN if f[j] >= 0 else None for f in first.values()],
            "lead": [None if np.isnan(x[i]) else round(float(x[i]), 1) for x in leads.values()],
        })
    page = {"months": data["periods"], "methods": ["My model", "BCPNN", "PRR", "GPS"], "cases": out}
    path = ROOT / "results" / "page_cases.json"
    path.write_text(json.dumps(page, separators=(",", ":")) + "\n")
    print(f"{len(out)} cases, {path.stat().st_size / 1024:.0f} KB")


if __name__ == "__main__":
    main()
