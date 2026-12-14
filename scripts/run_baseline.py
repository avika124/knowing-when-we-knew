"""The pair-baseline model next to the existing methods.

The design is fixed in data/reference/BASELINE_PLAN.md.  Every existing method
is recomputed in the same run and must match the published tables, so the
only thing this script adds is one more row per table.

    python scripts/run_baseline.py
"""

from __future__ import annotations

import json
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from kwwk import baseline, hmm, simulate  # noqa: E402
from kwwk.alarm import Method, eligible_scores, first_alarm  # noqa: E402
from kwwk.contingency import load_contingency  # noqa: E402
from kwwk.evaluate import operating_points, subset  # noqa: E402
from kwwk.experiment import cases_for, run_analysis, time_alarms  # noqa: E402
from kwwk.replay import run_replay, sequences  # noqa: E402
from kwwk.stats import cluster_bootstrap_mean, mcnemar_exact, sign_test  # noqa: E402

DATA = ROOT / "data" / "processed"
TABLES = ROOT / "results" / "tables"
MONTHLY_HAZARD = 1 - (1 - 0.02) ** (1 / 3)   # the prior hazard of 2% per quarter, per month

SCORE = "hmm_pb_logodds"
PAIR = Method("hmm_pb", "HMM (pair baseline)", SCORE, SCORE, 0.0, False, "belief >= 0.5", "hmm_pb")
HMM_LEVEL = "HMM (Baum-Welch, level)"
RIVALS = ("BCPNN", HMM_LEVEL)

# planted-signal study, as in run_injection.py
ONSET, REPLICATES, EFFECTS = (8, 20), 5, (2.0, 3.0, 5.0, 10.0)


def pair_scores(counts, params):
    """The pair-baseline score of every pair in every period."""
    rows = [
        pd.DataFrame({"pair_id": pid, "period": periods,
                      SCORE: baseline.filtered_log_odds(a, expected, params)})
        for pid, (periods, a, expected) in sequences(counts).items()
    ]
    return pd.concat(rows, ignore_index=True)


def add_pair_baseline(analysis, hazard):
    """Fit the model on the analysis's tuning pool, score every pair and tune its alarm."""
    fit = baseline.fit(analysis.train, baseline.default_params(p_shift=hazard))
    analysis.replay = analysis.replay.merge(pair_scores(analysis.counts, fit.params),
                                            on=["pair_id", "period"])
    analysis.methods = list(analysis.methods) + [PAIR]
    analysis.ops, analysis.tuned = operating_points(
        analysis.replay, analysis.methods, analysis.ids, analysis.target_far)
    analysis.pair_fit = fit
    return analysis


def describe(fit, analysis):
    return {
        "parameters": fit.params.as_dict(),
        "iterations": len(fit.log_likelihood),
        "converged": bool(fit.converged),
        "log_likelihood": float(fit.log_likelihood[-1]),
        "baum_welch_log_likelihood": float(analysis.fit.log_likelihood[-1]),
        "tuning_pairs": len(analysis.train),
        "matched_threshold": float(analysis.tuned[PAIR.key]),
    }


def same_as_published(new, published, keys, columns):
    """True if every existing method's rows equal the published table."""
    old = pd.read_csv(published)
    new = new[new["method"] != PAIR.label]
    merged = old.merge(new, on=keys, suffixes=("_old", "_new"), how="outer", indicator=True)
    ok = bool((merged["_merge"] == "both").all())
    for column in columns:
        a, b = merged[f"{column}_old"], merged[f"{column}_new"]
        if pd.api.types.is_numeric_dtype(a) and pd.api.types.is_numeric_dtype(b):
            ok &= bool(np.allclose(a.astype(float), b.astype(float), atol=5e-4, equal_nan=True))
        else:
            ok &= bool((a.fillna("") == b.fillna("")).all())
    return ok


def case_tests(alarms):
    """The planned comparisons on the evaluable cases at matched false alarms."""
    rows = alarms[(alarms["operating_point"] == "matched") & alarms["evaluable"].astype(bool)]
    standing = rows.pivot(index="pair_id", columns="method", values="standing_at_action").astype(bool)
    lead = rows.pivot(index="pair_id", columns="method", values="lead_months")
    out = []
    for ours, rival in [(PAIR.label, r) for r in RIVALS] + [(HMM_LEVEL, "BCPNN")]:
        a, b = standing[ours], standing[rival]
        only_a, only_b = int((a & ~b).sum()), int((~a & b).sum())
        gap = (lead[ours] - lead[rival]).dropna()
        out.append({
            "method": ours, "against": rival, "cases": len(a),
            "standing": int(a.sum()), "rival_standing": int(b.sum()),
            "only_method": only_a, "only_rival": only_b,
            "mcnemar_p": mcnemar_exact(only_a, only_b),
            "alarms": int(lead[ours].notna().sum()), "rival_alarms": int(lead[rival].notna().sum()),
            "both_alarm": len(gap), "earlier": int((gap > 0).sum()),
            "tied": int((gap == 0).sum()), "later": int((gap < 0).sum()),
            "median_gap_months": float(gap.median()) if len(gap) else float("nan"),
            "sign_test_p": sign_test(gap),
        })
    return pd.DataFrame(out)


def control_outcomes(analysis):
    """Whether each held-out control pair ever alarms, per method, at the matched threshold."""
    frames = []
    for m in analysis.methods:
        if m.label not in (PAIR.label,) + RIVALS:
            continue
        scores = eligible_scores(analysis.replay, m.score)
        for group, label in (("test_neg", 0), ("test_pos", 1)):
            block = subset(scores, analysis.ids[group])
            alarmed = first_alarm(block.to_numpy(), analysis.tuned[m.key]) >= 0
            frames.append(pd.DataFrame({"pair_id": block.index, "label": label,
                                        "method": m.label, "alarmed": alarmed}))
    return pd.concat(frames, ignore_index=True)


def control_tests(controls):
    out = []
    for label, name in ((0, "held-out negative controls"), (1, "held-out positive controls")):
        wide = controls[controls["label"] == label].pivot(
            index="pair_id", columns="method", values="alarmed").astype(bool)
        for rival in RIVALS:
            a, b = wide[PAIR.label], wide[rival]
            only_a, only_b = int((a & ~b).sum()), int((~a & b).sum())
            out.append({"group": name, "method": PAIR.label, "against": rival, "pairs": len(a),
                        "alarmed": int(a.sum()), "rival_alarmed": int(b.sum()),
                        "only_method": only_a, "only_rival": only_b,
                        "mcnemar_p": mcnemar_exact(only_a, only_b)})
    return pd.DataFrame(out)


def drift_check(analysis):
    """Do the negative controls that score highest have a reporting ratio that moved?

    Added after the first run, to explain it; see BASELINE_PLAN.md.  For each
    negative control: its peak score, and its observed-to-expected ratio in
    the first and second half of the window.
    """
    negatives = analysis.ids["tune_neg"] + analysis.ids["test_neg"]
    peak = subset(eligible_scores(analysis.replay, SCORE), negatives).max(axis=1)
    rows = []
    for pid, block in analysis.replay[analysis.replay["pair_id"].isin(set(negatives))].sort_values(
            "period").groupby("pair_id", sort=True):
        a, e = block["a"].to_numpy(dtype=float), block["expected"].to_numpy(dtype=float)
        half = len(a) // 2
        first = (a[:half].sum() + 0.5) / (e[:half].sum() + 0.5)
        second = (a[half:].sum() + 0.5) / (e[half:].sum() + 0.5)
        rows.append({"pair_id": pid, "reports": int(a.sum()), "peak_score": float(peak[pid]),
                     "ratio_first_half": first, "ratio_second_half": second,
                     "log_change": abs(float(np.log(second / first)))})
    table = pd.DataFrame(rows)
    table = table[np.isfinite(table["peak_score"])].sort_values("peak_score", ascending=False)
    enough = table[table["reports"] >= 30]
    summary = {
        "negative_controls_with_three_reports": len(table),
        "peak_at_least_0": int((table["peak_score"] >= 0).sum()),
        "peak_at_least_10": int((table["peak_score"] >= 10).sum()),
        "pairs_with_30_reports": len(enough),
        "spearman_peak_vs_change": float(enough["peak_score"].corr(enough["log_change"],
                                                                 method="spearman")),
        "median_log_change_top_20": float(table.head(20)["log_change"].median()),
        "median_log_change_rest": float(table.iloc[20:]["log_change"].median()),
    }
    return table.reset_index(drop=True), summary


def score_fold(analysis, effect, seed, fold):
    """Per-stream outcomes for one fold and one effect size, as in run_injection.py."""
    counts = analysis.counts
    base = counts[counts["pair_id"].isin(analysis.ids["test_neg"])]
    pool_counts = counts[counts["pair_id"].isin(analysis.pool)]
    horizon = counts["period"].nunique()
    rng = np.random.default_rng(seed)
    injected, truth = simulate.inject(base, rng, effect, ONSET, REPLICATES, prefix=f"f{fold}r")
    replay, _ = run_replay(pd.concat([pool_counts, injected], ignore_index=True),
                           analysis.models, analysis.pool)
    replay = replay.merge(pair_scores(injected, analysis.pair_fit.params),
                          on=["pair_id", "period"], how="left")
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


def planted(folds):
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
        for m in folds[0].methods:
            det, det_lo, det_hi = cluster_bootstrap_mean(wide["detected"][m.label], source)
            summary.append({
                "effect": effect, "method": m.label, "n": len(source),
                "detected": det, "detected_low": det_lo, "detected_high": det_hi,
                "alarmed_before_onset": float(wide["alarmed_before_onset"][m.label].mean()),
                "mean_delay": float(np.nanmean(wide["delay"][m.label])),
            })
        for rival in RIVALS:
            d, d_lo, d_hi = cluster_bootstrap_mean(
                wide["detected"][PAIR.label] - wide["detected"][rival], source)
            t, t_lo, t_hi = cluster_bootstrap_mean(
                wide["delay"][PAIR.label] - wide["delay"][rival], source)
            gaps.append({
                "effect": effect, "method": PAIR.label, "against": rival,
                "detected_gap": d, "detected_gap_low": d_lo, "detected_gap_high": d_hi,
                "delay_gap": t, "delay_gap_low": t_lo, "delay_gap_high": t_hi,
            })
    return pd.DataFrame(summary), pd.DataFrame(gaps)


def main():
    warnings.filterwarnings("ignore", category=RuntimeWarning)
    pd.set_option("display.width", 250)
    pd.set_option("display.max_colwidth", 60)
    started = time.time()
    parameters, reproduced = {}, {}

    # ---- 1. the extended monthly replay -----------------------------------
    history = load_contingency(DATA / "contingency_monthly.csv.gz")
    analysis = run_analysis(history, cases_for(None), "2004-01", "2019-12",
                            hold_out_case_drugs=True,
                            start=hmm.default_params(p_shift=MONTHLY_HAZARD))
    add_pair_baseline(analysis, MONTHLY_HAZARD)
    parameters["extended_monthly"] = describe(analysis.pair_fit, analysis)
    print(f"monthly fit done after {time.time() - started:.0f}s", flush=True)
    print(json.dumps(parameters["extended_monthly"], indent=2), flush=True)

    alarms = time_alarms(analysis)
    reproduced["case_alarms"] = same_as_published(
        alarms, TABLES / "extended_monthly_case_alarms.csv",
        ["pair_id", "method", "operating_point"], ["alarm_period", "lead_months"])
    reproduced["operating_points"] = same_as_published(
        analysis.ops.round(4), TABLES / "extended_monthly_operating_points.csv",
        ["method", "operating_point"], ["far_tune_neg", "far_test_neg", "sens_test_pos"])

    alarms[alarms["method"] == PAIR.label].to_csv(TABLES / "baseline_case_alarms.csv", index=False)
    analysis.ops[analysis.ops["method"].isin((PAIR.label,) + RIVALS)].round(4).to_csv(
        TABLES / "baseline_operating_points.csv", index=False)
    tests = case_tests(alarms)
    tests.round(4).to_csv(TABLES / "baseline_tests.csv", index=False)
    controls = control_outcomes(analysis)
    controls.to_csv(TABLES / "baseline_controls.csv", index=False)
    fairness = control_tests(controls)
    fairness.round(4).to_csv(TABLES / "baseline_control_tests.csv", index=False)

    drift, parameters["drift_check"] = drift_check(analysis)
    drift.round(4).to_csv(TABLES / "baseline_drift.csv", index=False)

    print("\n== operating points ==")
    print(analysis.ops[analysis.ops["method"].isin((PAIR.label,) + RIVALS)].round(3).to_string(index=False))
    print("\n== cases ==")
    print(tests.round(4).to_string(index=False))
    print("\n== controls ==")
    print(fairness.round(4).to_string(index=False))
    print("\n== drift check ==")
    print(json.dumps(parameters["drift_check"], indent=2), flush=True)

    # ---- 2. planted signals -----------------------------------------------
    quarterly = load_contingency(DATA / "contingency.csv")
    primary = cases_for(tiers=("core", "stretch"))
    folds = [
        run_analysis(quarterly, primary, "2004Q1", "2010Q4"),
        run_analysis(quarterly, primary, "2004Q1", "2010Q4", swap=True, hold_out_case_drugs=True),
    ]
    for f, fold in enumerate(folds):
        add_pair_baseline(fold, 0.02)
        parameters[f"planted_fold_{f}"] = describe(fold.pair_fit, fold)
    print(f"quarterly fits done after {time.time() - started:.0f}s", flush=True)

    summary, gaps = planted(folds)
    reproduced["injection"] = same_as_published(
        summary.round(4), TABLES / "injection.csv", ["effect", "method"],
        ["detected", "alarmed_before_onset", "mean_delay"])
    summary[summary["method"].isin((PAIR.label,) + RIVALS)].round(4).to_csv(
        TABLES / "baseline_injection.csv", index=False)
    gaps.round(4).to_csv(TABLES / "baseline_injection_gaps.csv", index=False)

    print("\n== planted signals ==")
    print(summary[summary["method"].isin((PAIR.label,) + RIVALS)].round(3).to_string(index=False))
    print(gaps.round(3).to_string(index=False))

    parameters["existing_methods_reproduced"] = reproduced
    (TABLES / "baseline_parameters.json").write_text(json.dumps(parameters, indent=2) + "\n")
    print("\nexisting methods reproduced:", reproduced)
    print(f"total {time.time() - started:.0f}s")
    if not all(reproduced.values()):
        raise SystemExit("an existing method no longer matches its published table")


if __name__ == "__main__":
    main()
