"""Check that the conclusions survive different analysis choices.

Two choices in the main experiment are judgement calls: how many drug reports
a control pair needs to be kept, and the false-alarm rate the thresholds are
matched to.  This script reruns the replay over a grid of both and records,
for every method, the held-out error rates and how many historical cases had
an alarm before the FDA action.

    python scripts/run_sensitivity.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from kwwk.contingency import load_contingency  # noqa: E402
from kwwk.experiment import cases_for, run_analysis, time_alarms  # noqa: E402

FIRST, LAST = "2004Q1", "2010Q4"
MIN_REPORTS = (50, 100, 200)
TARGET_FAR = (0.05, 0.10, 0.20)


def main():
    history = load_contingency(ROOT / "data" / "processed" / "contingency.csv")
    primary = cases_for(tiers=("core", "stretch"))

    rows = []
    for min_reports in MIN_REPORTS:
        for target in TARGET_FAR:
            analysis = run_analysis(history, primary, FIRST, LAST, min_reports, target)
            alarms = time_alarms(analysis)
            alarms = alarms[alarms["evaluable"].astype(bool)]
            for kind in ("conventional", "matched"):
                for m in analysis.methods:
                    op = analysis.ops[(analysis.ops["method"] == m.label)
                                      & (analysis.ops["operating_point"] == kind)]
                    if op.empty:
                        continue
                    hits = alarms[(alarms["method"] == m.label)
                                  & (alarms["operating_point"] == kind)]
                    rows.append({
                        "min_drug_reports": min_reports,
                        "target_far": target,
                        "operating_point": kind,
                        "method": m.label,
                        "n_test_neg": len(analysis.ids["test_neg"]),
                        "far_test_neg": round(float(op["far_test_neg"].iloc[0]), 4),
                        "sens_test_pos": round(float(op["sens_test_pos"].iloc[0]), 4),
                        "cases_alarm_before_action": int(hits["before_action"].sum()),
                        "cases_standing_at_action": int(hits["standing_at_action"].sum()),
                        "n_cases": int(hits["pair_id"].nunique()),
                    })
        print(f"min_drug_reports={min_reports} done", flush=True)

    out = ROOT / "results" / "tables" / "sensitivity.csv"
    table = pd.DataFrame(rows)
    # the conventional rules do not depend on the target, so keep them once
    conventional = table[table["operating_point"] == "conventional"].drop_duplicates(
        ["min_drug_reports", "method"]).assign(target_far=float("nan"))
    table = pd.concat([conventional, table[table["operating_point"] == "matched"]])
    table.to_csv(out, index=False)

    matched = table[table["operating_point"] == "matched"]
    print(matched.groupby(["min_drug_reports", "target_far"])[
        ["far_test_neg", "cases_alarm_before_action", "cases_standing_at_action"]
    ].agg(["min", "max"]).to_string())
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
