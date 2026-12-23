"""Download monthly report counts for the fresh cases of 2020 to 2026.

The cases are listed in data/reference/cases_fresh.json and were fixed before
this script was first run (see FRESH_PLAN.md).  About 30 requests.

    python scripts/fetch_fresh.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from fetch_data import contingency, daily_series  # noqa: E402

from kwwk.contingency import period_range  # noqa: E402
from kwwk.openfda import OpenFDAClient  # noqa: E402
from kwwk.reference import Pair, load_events, pair_id  # noqa: E402

FIRST, LAST = "2004-01", "2026-09"


def main():
    cases = json.loads((ROOT / "data" / "reference" / "cases_fresh.json").read_text())
    pairs = [Pair(pair_id(c["drug"], c["event"]), c["drug"], tuple(c["drug_terms"]), c["event"],
                  "case", 1, "eval") for c in cases]
    client = OpenFDAClient(ROOT / "data" / "raw")
    series = daily_series(client, pairs, load_events())
    table = contingency(series, pairs, period_range(FIRST, LAST, "M"), "M")
    table.to_csv(ROOT / "data" / "processed" / "fresh_monthly.csv", index=False)
    print(f"openFDA release {client.last_updated}, {client.n_requests} requests")


if __name__ == "__main__":
    main()
