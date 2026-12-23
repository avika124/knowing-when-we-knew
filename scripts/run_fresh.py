"""Test the timing claim on FDA actions from 2020 to 2026.

Runs the planned analysis in data/reference/FRESH_PLAN.md, and the part of
OLDER_PLAN.md that carries the unused cases of 2010 to 2019 to 2026.  The HMM keeps the
parameters published for the 2004 to 2019 replay, and every method gets the
one threshold that allows the same number of false alarms on the held-out
negative controls.

    python scripts/run_fresh.py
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

import run_speed  # noqa: E402
from run_speed import (  # noqa: E402
    BURN_IN, HIGH, HMM_LEVEL, LOW, PRIMARY, RIVALS, STATIC, data, eligible, level_scores,
    params_from,
)

from kwwk import prospective, speed  # noqa: E402
from kwwk.alarm import alarm_date, lead_time_months  # noqa: E402
from kwwk.contingency import load_contingency, period_end  # noqa: E402
from kwwk.experiment import cases_for, select_pairs, split_ids  # noqa: E402
from kwwk.reference import pair_id  # noqa: E402
from kwwk.replay import gps_by_quarter, sequences, static_scores  # noqa: E402
from kwwk.stats import mcnemar_exact  # noqa: E402

DATA, TABLES = ROOT / "data" / "processed", ROOT / "results" / "tables"
FIRST, LAST = "2004-01", "2026-09"


def case_list(name):
    cases = json.loads((ROOT / "data" / "reference" / name).read_text())
    return [dict(c, pair_id=pair_id(c["drug"], c["event"])) for c in cases]


def new_counts(name, history, first, last):
    """Counts for cases that are not in the committed snapshot.

    openFDA's monthly totals differ by up to 1.5% between two downloads of one
    release, so every pair uses the totals of the snapshot.
    """
    new = load_contingency(DATA / name, first, last)
    assert not set(new["pair_id"]) & set(history["pair_id"])
    totals = history.drop_duplicates("period").set_index("period")["n_total"]
    saved = new["period"].map(totals)
    assert ((new["n_total"] - saved).abs() / saved).max() < 0.02, "different openFDA releases"
    return new.assign(n_total=saved)


def load_everything():
    """The snapshot, the counts to score, and the original, fresh and unused cases."""
    old = cases_for()
    history = load_contingency(DATA / "contingency_monthly.csv.gz", FIRST, LAST)
    counts = pd.concat([prospective.window(history, old, FIRST, LAST)] + [
        new_counts(name, history, FIRST, LAST) for name in ("fresh_monthly.csv", "older_monthly.csv")],
        ignore_index=True)
    evaluable = [c for c in old if period_end(run_speed.FIRST) < pd.Timestamp(c["action_date"])
                 <= period_end(run_speed.LAST)]
    return history, counts, evaluable, case_list("cases_fresh.json"), case_list("cases_older.json")


def score_methods(pool, params):
    """Score matrix (scored pairs x months after the burn-in) for every method."""
    scored, static = data["scored"], data["static"]
    out = {HMM_LEVEL: level_scores(scored, params, len(data["periods"]))}
    for method, column in STATIC.items():
        wide = static.pivot(index="pair_id", columns="period", values=column)
        out[method] = eligible(wide.loc[scored], scored)
    gps = gps_by_quarter(static, set(pool))[0].pivot(
        index="pair_id", columns="period", values="eb05")
    out["GPS"] = eligible(gps.loc[scored], scored)
    return {m: s[:, BURN_IN:] for m, s in out.items()}


def outcomes(scores, thresholds, cases, offset):
    """Lead time and standing alarm for every case, one row per case and method."""
    months = data["periods"][BURN_IN:]
    rows = []
    for method, matrix in scores.items():
        for i, case in enumerate(cases):
            hit = matrix[offset + i] >= thresholds[method]
            action = pd.Timestamp(case["action_date"])
            known = [j for j, m in enumerate(months) if alarm_date(m) <= action]
            first = int(hit.argmax()) if hit.any() else -1
            lead = lead_time_months(months[first], action) if first >= 0 else np.nan
            rows.append({
                "pair_id": case["pair_id"], "action_date": case["action_date"], "method": method,
                "alarm_month": months[first] if first >= 0 else None, "lead_months": lead,
                "standing_at_action": bool(lead > 0 and hit[known[-1]]),
            })
    return pd.DataFrame(rows)


def compare(table, rival):
    lead = table.pivot(index="pair_id", columns="method", values="lead_months")
    standing = table.pivot(index="pair_id", columns="method",
                           values="standing_at_action").astype(bool)
    a, b = standing[HMM_LEVEL], standing[rival]
    return {
        "cases": len(lead), **speed.compare_leads(lead[HMM_LEVEL], lead[rival]),
        "hmm_standing": int(a.sum()), "rival_standing": int(b.sum()),
        "mcnemar_p": mcnemar_exact(int((a & ~b).sum()), int((~a & b).sum())),
    }


def horizon_check(scores, controls, old, offset):
    """Not planned: the old cases, with the replay ended at different dates.

    Also counts the controls that would alarm by the end of the data if each
    method kept the threshold set at that date.
    """
    months = data["periods"][BURN_IN:]
    rows = []
    for end in ("2019-12", "2021-12", "2023-12", LAST):
        width = months.index(end) + 1
        cut = {m: s[:, :width] for m, s in scores.items()}
        thresholds = {m: speed.threshold_allowing(s[:len(controls)].max(axis=1), PRIMARY)
                      for m, s in cut.items()}
        later = {m: int((s[:len(controls)].max(axis=1) >= thresholds[m]).sum())
                 for m, s in scores.items()}
        table = outcomes(cut, thresholds, old, offset)
        for rival in RIVALS:
            rows.append({"replay_ends": end, "rival": rival,
                         "hmm_threshold": thresholds[HMM_LEVEL], "rival_threshold": thresholds[rival],
                         "hmm_false_alarms_by_2026": later[HMM_LEVEL],
                         "rival_false_alarms_by_2026": later[rival], **compare(table, rival)})
    return pd.DataFrame(rows)


def main():
    warnings.filterwarnings("ignore", category=RuntimeWarning)
    history, counts, old, fresh, unused = load_everything()
    window = history[history["period"] <= run_speed.LAST]
    selected, _ = select_pairs(window, FIRST, run_speed.LAST, 100,
                               case_ids=[c["pair_id"] for c in cases_for()])
    ids = split_ids(selected)
    controls = ids["test_neg"]
    drug_of = counts.drop_duplicates("pair_id").set_index("pair_id")["drug"]
    case_drugs = {c["drug"] for c in cases_for()}
    pool = [p for p in ids["tune_neg"] + ids["tune_pos"] if drug_of[p] not in case_drugs]
    assert not {c["drug"] for c in fresh + unused} & set(drug_of[pool + controls])

    static = static_scores(counts)
    data.update(periods=sorted(counts["period"].unique()), static=static, seqs=sequences(counts),
                scored=controls + [c["pair_id"] for c in fresh + old + unused],
                cum_a=static.pivot(index="pair_id", columns="period", values="cum_a"))
    published = json.loads((TABLES / "extended_parameters.json").read_text())["extended_monthly"]
    assert published["n_pairs"]["test_neg"] == len(controls)
    scores = score_methods(pool, params_from(published["baum_welch"]))

    rows, kept = [], None
    for allowed in range(LOW, HIGH + 1):
        thresholds = {m: speed.threshold_allowing(s[:len(controls)].max(axis=1), allowed)
                      for m, s in scores.items()}
        reached = {m: int((s[:len(controls)].max(axis=1) >= thresholds[m]).sum())
                   for m, s in scores.items()}
        new = outcomes(scores, thresholds, fresh, len(controls))
        before = outcomes(scores, thresholds, old, len(controls) + len(fresh))
        added = outcomes(scores, thresholds, unused, len(controls) + len(fresh) + len(old))
        if allowed == PRIMARY:
            kept = new.assign(threshold=new["method"].map(thresholds))
        for name, table in (("fresh", new), ("old", before), ("all", pd.concat([new, before])),
                            ("2010 to 2019", added), ("all unused", pd.concat([new, added]))):
            for rival in RIVALS:
                rows.append({"cases_from": name, "rival": rival, "allowed_false_alarms": allowed,
                             "hmm_false_alarms": reached[HMM_LEVEL],
                             "rival_false_alarms": reached[rival], **compare(table, rival)})
    kept.round(4).to_csv(TABLES / "fresh_case_alarms.csv", index=False)
    table = pd.DataFrame(rows).round(4)
    table.to_csv(TABLES / "fresh_tests.csv", index=False)

    horizon = horizon_check(scores, controls, old, len(controls) + len(fresh)).round(4)
    horizon.to_csv(TABLES / "fresh_horizon.csv", index=False)

    pd.set_option("display.width", 260)
    pd.set_option("display.max_columns", 30)
    print(kept.pivot(index=["action_date", "pair_id"], columns="method",
                     values="lead_months").round(1).to_string())
    print(kept.pivot(index="pair_id", columns="method", values="alarm_month").to_string())
    print(table[table["allowed_false_alarms"] == PRIMARY].to_string(index=False))
    fresh_only = table[(table["cases_from"] == "fresh") & (table["rival"] == "BCPNN")]
    print(fresh_only[["allowed_false_alarms", "both_alarm", "earlier", "tied", "later",
                      "median_gap_months", "sign_test_p", "hmm_standing",
                      "rival_standing"]].to_string(index=False))
    print(horizon.drop(columns=["cases", "mcnemar_p"]).to_string(index=False))


if __name__ == "__main__":
    main()
