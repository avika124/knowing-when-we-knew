"""Walk-forward replay: settings re-learned every month from earlier data only.

The design is fixed in data/reference/PROSPECTIVE_PLAN.md.  The reference run
fits the settings once on the whole window, as the main replay does, and
applies the same burn-in.

    python scripts/run_prospective.py
"""

from __future__ import annotations

import sys
import warnings
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from kwwk import hmm, prospective  # noqa: E402
from kwwk.alarm import methods  # noqa: E402
from kwwk.contingency import load_contingency, period_end  # noqa: E402
from kwwk.experiment import cases_for, select_pairs, split_ids  # noqa: E402
from kwwk.stats import mcnemar_exact, sign_test  # noqa: E402

FIRST, LAST, BURN_IN = "2004-01", "2019-12", 12
MONTHLY_PRIOR = hmm.default_params(p_shift=1 - (1 - 0.02) ** (1 / 3))
HMM_LEVEL = "HMM (Baum-Welch, level)"


def ever(alarms, ids, label):
    """One row per (held-out pair, method): did it alarm in any period."""
    block = alarms[alarms["pair_id"].isin(set(ids))]
    out = block.groupby(["pair_id", "method"], sort=False)["alarm"].any().rename("alarmed")
    return out.reset_index().assign(label=label)


def compare(table, controls):
    """HMM (Baum-Welch, level) against each static method on the evaluable cases.

    The last columns compare false alarms on the held-out negative controls,
    pair by pair.  That test was added after the first run showed the rates
    had drifted apart; see PROSPECTIVE_PLAN.md.
    """
    rows = []
    negatives = controls[controls["label"] == 0].pivot(
        index="pair_id", columns="method", values="alarmed").astype(bool)
    wide = {column: table.pivot(index="pair_id", columns="method", values=column)
            for column in ("standing_at_action", "lead_months")}
    for rival in ("BCPNN", "PRR", "GPS"):
        ours = wide["standing_at_action"][HMM_LEVEL].astype(bool)
        theirs = wide["standing_at_action"][rival].astype(bool)
        only_ours, only_theirs = int((ours & ~theirs).sum()), int((~ours & theirs).sum())
        gap = (wide["lead_months"][HMM_LEVEL] - wide["lead_months"][rival]).dropna()
        rows.append({
            "rival": rival, "cases": len(ours),
            "hmm_standing": int(ours.sum()), "rival_standing": int(theirs.sum()),
            "mcnemar_p": mcnemar_exact(only_ours, only_theirs),
            "both_alarm": len(gap), "hmm_earlier": int((gap > 0).sum()),
            "tied": int((gap == 0).sum()), "hmm_later": int((gap < 0).sum()),
            "median_gap_months": float(gap.median()) if len(gap) else float("nan"),
            "sign_test_p": sign_test(gap),
            "negatives": len(negatives),
            "hmm_false_alarms": int(negatives[HMM_LEVEL].sum()),
            "rival_false_alarms": int(negatives[rival].sum()),
            "false_alarm_mcnemar_p": mcnemar_exact(
                int((negatives[HMM_LEVEL] & ~negatives[rival]).sum()),
                int((~negatives[HMM_LEVEL] & negatives[rival]).sum())),
        })
    return pd.DataFrame(rows)


def main():
    warnings.filterwarnings("ignore", category=RuntimeWarning)
    tables = ROOT / "results" / "tables"
    history = load_contingency(ROOT / "data" / "processed" / "contingency_monthly.csv.gz")
    cases = cases_for()
    for case in cases:
        action = pd.Timestamp(case["action_date"])
        case["evaluable"] = bool(period_end(FIRST) < action <= period_end(LAST))
    evaluable = [c["pair_id"] for c in cases if c["evaluable"]]

    # held-out pairs are the ones the main replay reports on
    selected, _ = select_pairs(history, FIRST, LAST, 100, case_ids=[c["pair_id"] for c in cases])
    ids = split_ids(selected)
    scored = [c["pair_id"] for c in cases] + ids["test_neg"] + ids["test_pos"]

    common = dict(burn_in=BURN_IN, start=MONTHLY_PRIOR)
    forward, settings = prospective.walk_forward(history, cases, FIRST, LAST, scored,
                                                 processes=4, **common)
    fixed = prospective.fixed_settings(history, cases, FIRST, LAST, scored, **common)
    settings.round(6).to_csv(tables / "prospective_settings.csv", index=False)

    order = [m.label for m in methods()]
    case_rows, summary, tests, control_rows = [], [], [], []
    for name, alarms in (("walk-forward", forward), ("whole window", fixed)):
        table = prospective.case_alarms(alarms, cases)
        table = table[table["pair_id"].isin(evaluable)]
        meta = {c["pair_id"]: c for c in cases}
        for column in ("evidence", "batch"):
            table[column] = table["pair_id"].map(lambda p: meta[p].get(column))
        case_rows.append(table.assign(settings=name))
        false_alarms = prospective.ever_alarmed(alarms, ids["test_neg"])
        sensitivity = prospective.ever_alarmed(alarms, ids["test_pos"])
        per_method = table.groupby("method", sort=False).agg(
            cases=("pair_id", "nunique"), alarm_before_action=("before_action", "sum"),
            standing_at_action=("standing_at_action", "sum")).reindex(order)
        per_method["far_held_out_negatives"] = false_alarms.reindex(order)
        per_method["sensitivity_held_out_positives"] = sensitivity.reindex(order)
        summary.append(per_method.reset_index().assign(settings=name))
        controls = pd.concat([ever(alarms, ids["test_neg"], 0), ever(alarms, ids["test_pos"], 1)],
                             ignore_index=True)
        control_rows.append(controls.assign(settings=name))
        tests.append(compare(table, controls).assign(settings=name))

    pd.concat(case_rows, ignore_index=True).to_csv(
        tables / "prospective_case_alarms.csv", index=False)
    pd.concat(control_rows, ignore_index=True).to_csv(
        tables / "prospective_control_alarms.csv", index=False)
    summary = pd.concat(summary, ignore_index=True).round(4)
    summary.to_csv(tables / "prospective_summary.csv", index=False)
    tests = pd.concat(tests, ignore_index=True).round(4)
    tests.to_csv(tables / "prospective_tests.csv", index=False)

    pd.set_option("display.width", 250)
    print(f"held-out negatives {len(ids['test_neg'])}, positives {len(ids['test_pos'])}, "
          f"evaluable cases {len(evaluable)}")
    print(summary.to_string(index=False))
    print(tests.to_string(index=False))


if __name__ == "__main__":
    main()
