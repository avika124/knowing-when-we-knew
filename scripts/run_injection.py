"""Plant signals in real control data and see which methods find them.

The parametric simulation (run_simulation.py) draws counts from the same
family the HMM assumes.  This study removes that advantage.  It takes real
held-out negative controls, adds extra drug-event reports from a random onset
on, and scores them with models and thresholds that never saw those controls:
Baum-Welch parameters learned on the tuning pairs, and alarm thresholds tuned
to 10% false alarms on the tuning negatives.

The reference set is used both ways round (two-fold cross-fitting), so every
negative control serves as a base stream once.  Differences between methods
come with bootstrap intervals that resample the source control pairs.

    python scripts/run_injection.py
"""

from __future__ import annotations

import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from kwwk import plots, simulate  # noqa: E402
from kwwk.alarm import eligible_scores, first_alarm  # noqa: E402
from kwwk.contingency import load_contingency  # noqa: E402
from kwwk.experiment import cases_for, run_analysis  # noqa: E402
from kwwk.replay import run_replay  # noqa: E402
from kwwk.stats import cluster_bootstrap_mean  # noqa: E402

FIRST, LAST = "2004Q1", "2010Q4"
ONSET = (8, 20)        # signals start in quarter 9-21 of 28
REPLICATES = 5         # copies of each control, each with its own onset
EFFECTS = (2.0, 3.0, 5.0, 10.0)   # the reporting ratio rises by effect - 1
REFERENCE = "BCPNN"    # the method every other one is compared against


def score_fold(analysis, effect, seed, fold):
    """Per-stream outcomes for one fold and one effect size."""
    counts = analysis.counts
    base = counts[counts["pair_id"].isin(analysis.ids["test_neg"])]
    pool_counts = counts[counts["pair_id"].isin(analysis.pool)]
    horizon = counts["period"].nunique()
    rng = np.random.default_rng(seed)
    injected, truth = simulate.inject(base, rng, effect, ONSET, REPLICATES, prefix=f"f{fold}r")
    # the tuning pool rides along so that the GPS prior is the one this fold tuned with
    replay, _ = run_replay(pd.concat([pool_counts, injected], ignore_index=True),
                           analysis.models, analysis.pool)
    rows = []
    for m in analysis.methods:
        scores = eligible_scores(replay, m.score).loc[truth.index]
        alarm = first_alarm(scores.to_numpy(), analysis.tuned[m.key])
        delay, premature, missed = simulate.detection_delay(
            alarm, truth["onset"].to_numpy(), horizon)
        rows.append(pd.DataFrame({
            "effect": effect, "method": m.label, "stream": truth.index,
            "source": truth["source"].to_numpy(),
            "detected": (~missed & ~premature).astype(float),
            "alarmed_before_onset": premature.astype(float), "delay": delay,
        }))
    return pd.concat(rows, ignore_index=True)


def main():
    warnings.filterwarnings("ignore", category=RuntimeWarning)
    history = load_contingency(ROOT / "data" / "processed" / "contingency.csv")
    primary = cases_for(tiers=("core", "stretch"))
    folds = [
        run_analysis(history, primary, FIRST, LAST),
        run_analysis(history, primary, FIRST, LAST, swap=True, hold_out_case_drugs=True),
    ]
    methods = folds[0].methods

    streams = []
    for e, effect in enumerate(EFFECTS):
        for f, analysis in enumerate(folds):
            streams.append(score_fold(analysis, effect, seed=2000 + 10 * e + f, fold=f))
        print(f"effect={effect} done", flush=True)
    streams = pd.concat(streams, ignore_index=True)

    summary, gaps = [], []
    for effect, block in streams.groupby("effect"):
        wide = {col: block.pivot(index="stream", columns="method", values=col)
                for col in ("detected", "delay", "alarmed_before_onset")}
        source = block.drop_duplicates("stream").set_index("stream")["source"].reindex(
            wide["detected"].index).to_numpy()
        for m in methods:
            det, det_lo, det_hi = cluster_bootstrap_mean(wide["detected"][m.label], source)
            summary.append({
                "effect": effect, "method": m.label, "n": len(source),
                "detected": det, "detected_low": det_lo, "detected_high": det_hi,
                "alarmed_before_onset": float(wide["alarmed_before_onset"][m.label].mean()),
                "mean_delay": float(np.nanmean(wide["delay"][m.label])),
            })
            if m.label == REFERENCE:
                continue
            d, d_lo, d_hi = cluster_bootstrap_mean(
                wide["detected"][m.label] - wide["detected"][REFERENCE], source)
            t, t_lo, t_hi = cluster_bootstrap_mean(
                wide["delay"][m.label] - wide["delay"][REFERENCE], source)
            gaps.append({
                "effect": effect, "method": m.label, "against": REFERENCE,
                "detected_gap": d, "detected_gap_low": d_lo, "detected_gap_high": d_hi,
                "delay_gap": t, "delay_gap_low": t_lo, "delay_gap_high": t_hi,
            })

    out = ROOT / "results"
    result = pd.DataFrame(summary)
    result.round(4).to_csv(out / "tables" / "injection.csv", index=False)
    pd.DataFrame(gaps).round(4).to_csv(out / "tables" / "injection_vs_bcpnn.csv", index=False)
    plots.setup()
    plots.injection(result, methods, out / "figures" / "injection.png", folds[0].target_far)
    pd.set_option("display.width", 220)
    print(result.round(2).to_string(index=False))
    print(pd.DataFrame(gaps).round(3).to_string(index=False))


if __name__ == "__main__":
    main()
