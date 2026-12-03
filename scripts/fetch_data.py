"""Download 2x2 report counts for every (drug, event) pair from openFDA.

Four daily series are needed per pair: all reports, reports with the drug,
reports with the event, and reports with both.  The first is shared by every
pair and the next two are shared across pairs, so the request count is roughly
(drugs + events + pairs).  Raw responses are cached under data/raw/, and the
same cache yields both the quarterly and the monthly tables.

    python scripts/fetch_data.py
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import date
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from kwwk.contingency import period_range, to_periods  # noqa: E402
from kwwk.openfda import OpenFDAClient  # noqa: E402
from kwwk.queries import both_clause, drug_clause, event_clause_for  # noqa: E402
from kwwk.reference import load_cases, load_events, load_pairs  # noqa: E402

COLUMNS = ["pair_id", "drug", "event", "group", "label", "split", "period",
           "a", "n_drug", "n_event", "n_total"]


def daily_series(client, pairs, events):
    """Daily counts for every series the pairs need, fetched once."""
    series = {"total": client.count_by_receivedate(None), "drug": {}, "event": {}, "both": {}}
    for i, pair in enumerate(pairs, 1):
        event = events[pair.event]
        drug_key = (pair.drug, pair.drug_terms)
        if drug_key not in series["drug"]:
            series["drug"][drug_key] = client.count_by_receivedate(drug_clause(pair.drug_terms))
        if pair.event not in series["event"]:
            series["event"][pair.event] = client.count_by_receivedate(event_clause_for(event))
        series["both"][pair.pair_id] = client.count_by_receivedate(
            both_clause(pair.drug_terms, event))
        if i % 25 == 0 or i == len(pairs):
            print(f"{i}/{len(pairs)} pairs  ({client.n_requests} API requests)", flush=True)
    return series


def contingency(series, pairs, periods, freq):
    """Tidy table of (a, n_drug, n_event, n_total) per pair and period."""
    total = to_periods(series["total"], periods, freq)
    drug = {k: to_periods(v, periods, freq) for k, v in series["drug"].items()}
    event = {k: to_periods(v, periods, freq) for k, v in series["event"].items()}
    rows = []
    for pair in pairs:
        both = to_periods(series["both"][pair.pair_id], periods, freq)
        for label, a, n_drug, n_event, n_total in zip(
            periods, both, drug[(pair.drug, pair.drug_terms)], event[pair.event], total
        ):
            rows.append((pair.pair_id, pair.drug, pair.event, pair.group, pair.label,
                         pair.split, label, a, n_drug, n_event, n_total))
    return pd.DataFrame(rows, columns=COLUMNS)


def counts_excluding(client, events, periods, target, masker):
    """2x2 counts for ``target`` after removing every report that mentions ``masker``.

    Used for the masking analysis: a flood of reports for one drug inflates the
    background event rate that every other drug is compared against.  The
    removal is done by inclusion-exclusion on the report counts.
    """
    t_drug, m_drug = drug_clause(target["drug_terms"]), drug_clause(masker["drug_terms"])
    event = event_clause_for(events[target["event"]])

    def series(search):
        return to_periods(client.count_by_receivedate(search), periods, "Q")

    total, n_target, n_masker = series(None), series(t_drug), series(m_drug)
    n_event, a = series(event), series(f"{t_drug} AND {event}")
    masker_event = series(f"{m_drug} AND {event}")
    both_drugs = series(f"{t_drug} AND {m_drug}")
    both_drugs_event = series(f"{t_drug} AND {m_drug} AND {event}")
    return pd.DataFrame({
        "period": periods,
        "a": [x - y for x, y in zip(a, both_drugs_event)],
        "n_drug": [x - y for x, y in zip(n_target, both_drugs)],
        "n_event": [x - y for x, y in zip(n_event, masker_event)],
        "n_total": [x - y for x, y in zip(total, n_masker)],
    })


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--first", default="2004Q1", help="first quarter to keep")
    parser.add_argument("--last", default="2026Q3", help="last complete quarter to keep")
    parser.add_argument("--out", default=str(ROOT / "data" / "processed"))
    parser.add_argument("--cache", default=str(ROOT / "data" / "raw"))
    args = parser.parse_args()

    client = OpenFDAClient(args.cache)
    events = load_events()
    pairs = load_pairs()
    series = daily_series(client, pairs, events)

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    quarters = period_range(args.first, args.last, "Q")
    contingency(series, pairs, quarters, "Q").to_csv(out / "contingency.csv", index=False)

    # The monthly table covers the same span: first month of the first quarter
    # to last month of the last quarter.
    first_month = str(pd.Period(args.first, freq="Q").asfreq("M", how="start"))
    last_month = str(pd.Period(args.last, freq="Q").asfreq("M", how="end"))
    months = period_range(first_month, last_month, "M")
    contingency(series, pairs, months, "M").to_csv(
        out / "contingency_monthly.csv.gz", index=False,
        compression={"method": "gzip", "mtime": 0})

    # Masking analysis: rosiglitazone -> MI with rofecoxib (Vioxx) reports removed.
    cases = {(c["drug"], c["event"]): c for c in load_cases()}
    counts_excluding(client, events, quarters, cases[("rosiglitazone", "acute_mi")],
                     cases[("rofecoxib", "acute_mi")]).to_csv(
        out / "rosiglitazone_mi_excluding_rofecoxib.csv", index=False)

    (out / "snapshot.json").write_text(json.dumps({
        "source": "openFDA drug adverse event API (FAERS)",
        "openfda_last_updated": client.last_updated,
        "fetched_on": date.today().isoformat(),
        "first_period": args.first,
        "last_period": args.last,
        "n_pairs": len(pairs),
    }, indent=2) + "\n")
    print(f"wrote tables to {out}")


if __name__ == "__main__":
    main()
