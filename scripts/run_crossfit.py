"""Cross-fitted error rates: every control pair scored out of sample once.

The main experiment tunes on one half of the reference set and reports on the
other, so its error rates rest on about 90 negative controls.  Here the two
halves are also swapped.  Each control pair is then scored by a model and
thresholds that never saw it, and the two folds are pooled, which doubles the
sample behind every rate and shows the results do not depend on which half
was held out.

    python scripts/run_crossfit.py
"""

from __future__ import annotations

import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from kwwk.alarm import eligible_scores, first_alarm  # noqa: E402
from kwwk.contingency import load_contingency  # noqa: E402
from kwwk.evaluate import cluster_interval, subset  # noqa: E402
from kwwk.experiment import cases_for, run_analysis  # noqa: E402
from kwwk.stats import cluster_bootstrap_mean  # noqa: E402

FIRST, LAST = "2004Q1", "2010Q4"


def alarmed(analysis, method, kind, group):
    """Whether each held-out pair of a fold ever alarms, as a Series indexed by pair."""
    if kind == "conventional":
        matrix = eligible_scores(analysis.replay, method.conv_score)
        threshold, strict = method.conv_threshold, method.conv_strict
    else:
        matrix = eligible_scores(analysis.replay, method.score)
        threshold, strict = analysis.tuned[method.key], False
    block = subset(matrix, analysis.ids[group])
    return pd.Series(first_alarm(block.to_numpy(), threshold, strict) >= 0, index=block.index)


def main():
    warnings.filterwarnings("ignore", category=RuntimeWarning)
    history = load_contingency(ROOT / "data" / "processed" / "contingency.csv")
    primary = cases_for(tiers=("core", "stretch"))
    folds = [
        run_analysis(history, primary, FIRST, LAST),
        run_analysis(history, primary, FIRST, LAST, swap=True, hold_out_case_drugs=True),
    ]
    drug_of = folds[0].counts.drop_duplicates("pair_id").set_index("pair_id")["drug"]
    methods = folds[0].methods

    rows, flags = [], {}
    for m in methods:
        for kind in ("conventional", "matched"):
            if kind == "conventional" and not m.has_conventional:
                continue
            row = {"method": m.label, "operating_point": kind}
            for group, name in (("test_neg", "false_alarms"), ("test_pos", "sensitivity")):
                pooled = pd.concat([alarmed(f, m, kind, group) for f in folds])
                low, high = cluster_interval(pooled.to_numpy(), drug_of.reindex(pooled.index).to_numpy())
                row.update({f"n_{name}": len(pooled), name: float(pooled.mean()),
                            f"{name}_low": low, f"{name}_high": high})
                flags[(m.label, kind, group)] = pooled
            row["fold_thresholds"] = (
                "; ".join(f"{f.tuned[m.key]:.4g}" for f in folds) if kind == "matched" else "")
            rows.append(row)
    table = pd.DataFrame(rows)
    out = ROOT / "results" / "tables"
    table.round(4).to_csv(out / "crossfit_operating_points.csv", index=False)

    # Paired difference in sensitivity at the matched point, each method against BCPNN.
    reference = flags[("BCPNN", "matched", "test_pos")]
    paired = []
    for m in methods:
        mine = flags[(m.label, "matched", "test_pos")].reindex(reference.index)
        gap = mine.astype(float) - reference.astype(float)
        point, low, high = cluster_bootstrap_mean(gap.to_numpy(), drug_of.reindex(gap.index).to_numpy())
        paired.append({"method": m.label, "sensitivity_minus_bcpnn": point,
                       "low": low, "high": high, "n_pairs": len(gap)})
    pd.DataFrame(paired).round(4).to_csv(out / "crossfit_sensitivity_vs_bcpnn.csv", index=False)

    pd.set_option("display.width", 220)
    print(table.drop(columns="fold_thresholds").round(3).to_string(index=False))
    print(pd.DataFrame(paired).round(3).to_string(index=False))


if __name__ == "__main__":
    main()
