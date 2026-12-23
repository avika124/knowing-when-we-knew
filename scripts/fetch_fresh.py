"""Download monthly report counts for the cases added after the paper.

These are the fresh cases of 2020 to 2026 (cases_fresh.json, FRESH_PLAN.md) and
the unused cases of 2010 to 2019 (cases_older.json, OLDER_PLAN.md).  Each list
was fixed before its counts were first downloaded.  About 100 requests.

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
CASE_LISTS = {"cases_fresh.json": "fresh_monthly.csv", "cases_older.json": "older_monthly.csv"}


def main():
    client, events = OpenFDAClient(ROOT / "data" / "raw"), load_events()
    for source, target in CASE_LISTS.items():
        cases = json.loads((ROOT / "data" / "reference" / source).read_text())
        pairs = [Pair(pair_id(c["drug"], c["event"]), c["drug"], tuple(c["drug_terms"]),
                      c["event"], "case", 1, "eval") for c in cases]
        table = contingency(daily_series(client, pairs, events), pairs,
                            period_range(FIRST, LAST, "M"), "M")
        table.to_csv(ROOT / "data" / "processed" / target, index=False)
    print(f"openFDA release {client.last_updated}, {client.n_requests} requests")


if __name__ == "__main__":
    main()
