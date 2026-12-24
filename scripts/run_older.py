"""Repeat the speed check on FDA actions of 2010 to 2019 that were never used.

Runs the planned analysis in data/reference/OLDER_PLAN.md.  Everything is as in
run_speed.py except the cases, and the original cases are scored again to show
that the published numbers come out.

    python scripts/run_older.py
"""

from __future__ import annotations

import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from run_fresh import case_list, new_counts  # noqa: E402
from run_speed import (  # noqa: E402
    FIRST, HIGH, HMM_LEVEL, LAST, LOW, PRIMARY, RIVALS, TABLES, check_published, data, pair_table,
    sweep, walk_forward, whole_window,
)

from kwwk import prospective, speed  # noqa: E402
from kwwk.contingency import load_contingency, period_end  # noqa: E402
from kwwk.experiment import cases_for, select_pairs, split_ids  # noqa: E402
from kwwk.replay import sequences, static_scores  # noqa: E402


def load_everything():
    """Fill ``data`` and return the tuning counts, control ids, and original and new cases."""
    history = load_contingency(ROOT / "data" / "processed" / "contingency_monthly.csv.gz")
    every_case, new = cases_for(), case_list("cases_older.json")
    original = [c for c in every_case
                if period_end(FIRST) < pd.Timestamp(c["action_date"]) <= period_end(LAST)]
    selected, _ = select_pairs(history, FIRST, LAST, 100, case_ids=[c["pair_id"] for c in every_case])
    controls = split_ids(selected)["test_neg"]
    counts = prospective.window(history, every_case, FIRST, LAST)
    controls_drugs = set(counts.loc[~counts["pair_id"].isin(
        [c["pair_id"] for c in every_case]), "drug"])
    assert not {c["drug"] for c in new} & controls_drugs, "a new case drug is also a control"
    everything = pd.concat([counts, new_counts("older_monthly.csv", history, FIRST, LAST)],
                           ignore_index=True)
    static = static_scores(everything)
    cases = original + new
    data.update(periods=sorted(everything["period"].unique()), static=static,
                seqs=sequences(everything), scored=controls + [c["pair_id"] for c in cases],
                cum_a=static.pivot(index="pair_id", columns="period", values="cum_a"))
    return counts, controls, original, new


def main():
    warnings.filterwarnings("ignore", category=RuntimeWarning)
    counts, controls, original, new = load_everything()
    cases, case_drugs = original + new, {c["drug"] for c in cases_for()}
    settings = pd.read_csv(TABLES / "prospective_settings.csv").set_index("period")

    seen = case_drugs | {c["drug"] for c in case_list("cases_fresh.json")}
    is_new = np.array([False] * len(original) + [True] * len(new))
    groups = {"new": is_new, "original": ~is_new, "together": np.ones(len(cases), dtype=bool),
              "new, drug not seen before": is_new & [c["drug"] not in seen for c in cases]}
    drug_of = counts.drop_duplicates("pair_id").set_index("pair_id")["drug"]
    control_drugs, own_drugs = drug_of[controls].to_numpy(), np.array([c["drug"] for c in cases])

    rows, pairs = [], []
    for name, scores in (("walk-forward", walk_forward(counts, case_drugs, settings)),
                         ("whole window", whole_window(counts, case_drugs))):
        result = {m: sweep(s, controls, cases) for m, s in scores.items()}
        if name == "walk-forward":
            check_published({m: sweep(s, controls, original) for m, s in scores.items()},
                            controls, original)
            print("a target of 10% gives the published walk-forward run")
        table = pair_table(result, controls, cases).assign(settings=name)
        pairs.append(table[table["pair_id"].isin([c["pair_id"] for c in new])])
        for rival in RIVALS:
            ours, theirs = result[HMM_LEVEL], result[rival]
            for n in range(LOW, HIGH + 1):
                i, j = (speed.target_for(r["controls"] >= 0, n) for r in (ours, theirs))
                for group, keep in groups.items():
                    row = {"settings": name, "cases": group, "rival": rival,
                           "allowed_false_alarms": n,
                           "hmm_false_alarms": int((ours["controls"][i] >= 0).sum()),
                           "rival_false_alarms": int((theirs["controls"][j] >= 0).sum()),
                           **speed.compare_leads(ours["leads"][i][keep], theirs["leads"][j][keep])}
                    if n == PRIMARY:
                        row["net_low"], row["net_high"] = speed.bootstrap_net_earlier(
                            *((r["controls"] >= 0, r["leads"][:, keep]) for r in (ours, theirs)),
                            control_drugs, own_drugs[keep], PRIMARY / len(controls))
                    rows.append(row)

    table = pd.DataFrame(rows).round(4)
    published = pd.read_csv(TABLES / "speed_tests.csv")
    columns = ["settings", "rival", "allowed_false_alarms", "earlier", "tied", "later"]
    assert table.loc[table["cases"] == "original", columns].reset_index(drop=True).equals(
        published[columns]), "the original cases do not give the published numbers"
    print("the original cases give the published numbers at every line-up")
    table.to_csv(TABLES / "older_tests.csv", index=False)
    pairs = pd.concat(pairs).drop(columns="case").round(2)
    pairs.to_csv(TABLES / "older_pairs.csv", index=False)

    pd.set_option("display.width", 260)
    pd.set_option("display.max_columns", 30)
    first = pairs[pairs["settings"] == "walk-forward"]
    print(first.pivot(index="pair_id", columns="method", values="first_alarm").to_string())
    print(table[table["allowed_false_alarms"] == PRIMARY].to_string(index=False))
    print(table[(table["cases"] == "new") & (table["rival"] == "BCPNN")].drop(
        columns=["cases", "rival", "net_low", "net_high"]).to_string(index=False))


if __name__ == "__main__":
    main()
