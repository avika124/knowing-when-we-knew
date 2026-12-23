"""Download the same-illness comparison group for every pair from openFDA.

For each drug: the illnesses it is reported for (ILLNESS_PLAN.md has the rule),
then the daily number of reports that carry one of them and do not mention the
drug.  For each pair: how many of those reports name the event.  That is about
820 requests, under the 1,000 a day openFDA allows without a key.  Responses
are cached in data/raw/, so an interrupted run picks up where it stopped.

    python scripts/fetch_illness.py
"""

from __future__ import annotations

import json
import sys
from concurrent.futures import ThreadPoolExecutor
from datetime import date
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from kwwk.contingency import load_contingency, period_range, to_periods  # noqa: E402
from kwwk.experiment import select_pairs  # noqa: E402
from kwwk.illness import choose_illnesses  # noqa: E402
from kwwk.openfda import OpenFDAClient  # noqa: E402
from kwwk.queries import (  # noqa: E402
    INDICATION_FIELD, drug_clause, event_clause_for, illness_clause, received_between,
)
from kwwk.reference import load_events, load_pairs  # noqa: E402

DATA = ROOT / "data" / "processed"
FIRST, LAST = "2004-01", "2019-12"
WINDOW = received_between("20040101", "20191231")
WORKERS = 3   # with the pause in the client this stays under 240 requests a minute


def main():
    client = OpenFDAClient(ROOT / "data" / "raw", pause=0.6)
    history = load_contingency(DATA / "contingency.csv")
    counts, _ = select_pairs(history, "2004Q1", "2019Q4", 100)
    wanted = set(counts["pair_id"])
    pairs = [p for p in load_pairs() if p.pair_id in wanted]
    events = load_events()
    n_drug = counts.drop_duplicates(["drug", "period"]).groupby("drug")["n_drug"].sum()
    n_all = int(counts.drop_duplicates("period")["n_total"].sum())
    names = {}
    for p in pairs:
        names.setdefault(p.drug, set()).update(p.drug_terms)
    names = {d: tuple(sorted(t)) for d, t in names.items()}

    everything = client.top_terms(WINDOW, INDICATION_FIELD)

    def illnesses(drug):
        found = client.top_terms(f"{drug_clause(names[drug])} AND {WINDOW}", INDICATION_FIELD)
        return drug, choose_illnesses(found, int(n_drug[drug]), everything, n_all)

    with ThreadPoolExecutor(WORKERS) as pool:
        chosen = dict(pool.map(illnesses, names))
        (DATA / "illness_terms.json").write_text(json.dumps({
            "source": "openFDA drug adverse event API (FAERS)", "fetched_on": date.today().isoformat(),
            "window": [FIRST, LAST], "illnesses": dict(sorted(chosen.items())),
        }, indent=1) + "\n")
        with_group = [d for d in names if chosen[d]]
        print(f"{len(with_group)} of {len(names)} drugs have a same-illness group", flush=True)

        group = {d: f"{illness_clause(chosen[d])} AND NOT {drug_clause(names[d])}"
                 for d in with_group}
        sizes = dict(zip(with_group, pool.map(
            lambda d: client.count_by_receivedate(group[d]), with_group)))
        print("group sizes done", flush=True)
        used = [p for p in pairs if p.drug in group]
        hits = pool.map(lambda p: client.count_by_receivedate(
            f"{group[p.drug]} AND {event_clause_for(events[p.event])}"), used)

        months = period_range(FIRST, LAST, "M")
        frames = []
        for i, (pair, found) in enumerate(zip(used, hits), 1):
            frames.append(pd.DataFrame({
                "pair_id": pair.pair_id, "period": months,
                "n_ill": to_periods(sizes[pair.drug], months, "M"),
                "n_ill_event": to_periods(found, months, "M"),
            }))
            if i % 50 == 0 or i == len(used):
                print(f"{i}/{len(used)} pairs  ({client.n_requests} API requests)", flush=True)

    pd.concat(frames, ignore_index=True).to_csv(
        DATA / "illness_monthly.csv.gz", index=False, compression={"method": "gzip", "mtime": 0})


if __name__ == "__main__":
    main()
