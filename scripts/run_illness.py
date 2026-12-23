"""Compare each drug with other drugs for the same illness, against the usual background.

Runs the planned analysis in data/reference/ILLNESS_PLAN.md: the extended
monthly replay and the planted-signal study, each with the old comparison (all
other drugs) and the new one (background rate scaled by the illness factor).
The old comparison must reproduce the published tables.

    python scripts/run_illness.py
"""

from __future__ import annotations

import sys
import warnings
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

import run_extended  # noqa: E402
import run_injection  # noqa: E402
from kwwk.alarm import eligible_scores, first_alarm  # noqa: E402
from kwwk.contingency import load_contingency  # noqa: E402
from kwwk.evaluate import subset  # noqa: E402
from kwwk.experiment import cases_for, run_analysis, time_alarms  # noqa: E402
from kwwk.illness import add_illness_factor  # noqa: E402
from kwwk.stats import cluster_bootstrap_mean, mcnemar_exact, sign_test  # noqa: E402

DATA = ROOT / "data" / "processed"
TABLES = ROOT / "results" / "tables"
OLD, NEW = "all drugs", "same illness"
HMM = "HMM (Baum-Welch, level)"
METHODS = (HMM, "BCPNN", "PRR", "GPS")
WORKERS = 4


def load(arm, data, first, last):
    """Counts in a window, with the illness factor attached for the new comparison."""
    counts = load_contingency(DATA / data, first, last)
    if arm == OLD:
        return counts
    illness = pd.read_csv(DATA / "illness_monthly.csv.gz")
    if "Q" in first:
        illness["period"] = (illness["period"].str[:4] + "Q"
                             + ((illness["period"].str[5:].astype(int) - 1) // 3 + 1).astype(str))
        illness = illness.groupby(["pair_id", "period"], as_index=False).sum()
    return add_illness_factor(counts, illness)


def replay_arm(arm):
    """The extended monthly replay: case alarms, control alarms, thresholds and ratios."""
    warnings.filterwarnings("ignore", category=RuntimeWarning)
    config = next(c for c in run_extended.CONFIGS if c["name"] == "extended_monthly")
    analysis = run_analysis(
        load(arm, config["data"], config["first"], config["last"]), cases_for(config["tiers"]),
        config["first"], config["last"], hold_out_case_drugs=config["hold_out"],
        start=config["start"])
    controls = []
    for m in analysis.methods:
        scores = eligible_scores(analysis.replay, m.score)
        for group in ("test_neg", "test_pos"):
            block = subset(scores, analysis.ids[group])
            controls.append(pd.DataFrame({
                "comparison": arm, "method": m.label, "group": group, "pair_id": block.index,
                "alarmed": first_alarm(block.to_numpy(), analysis.tuned[m.key]) >= 0}))
    last = analysis.replay[analysis.replay["period"] == config["last"]]
    # the reporting ratio at the end of the window; pairs with no joint report have ratio 0
    ratio = last["prr"].where(last["cum_a"] > 0, 0.0)
    ratios = last.assign(comparison=arm, ratio=ratio)[
        ["comparison", "pair_id", "drug", "event", "group", "label", "split", "cum_a", "ratio"]]
    return {"alarms": time_alarms(analysis).assign(comparison=arm),
            "controls": pd.concat(controls, ignore_index=True), "ratios": ratios,
            "ops": analysis.ops.assign(comparison=arm)}


def planted_arm(arm, fold):
    """The planted-signal study for one comparison and one half of the reference set."""
    warnings.filterwarnings("ignore", category=RuntimeWarning)
    first, last = run_injection.FIRST, run_injection.LAST
    primary = cases_for(tiers=("core", "stretch"))
    split = dict(swap=True, hold_out_case_drugs=True) if fold else {}
    analysis = run_analysis(load(arm, "contingency.csv", first, last), primary, first, last, **split)
    return pd.concat([
        run_injection.score_fold(analysis, effect, seed=2000 + 10 * e + fold, fold=fold)
        for e, effect in enumerate(run_injection.EFFECTS)
    ], ignore_index=True).assign(comparison=arm)


def paired(a, b):
    """Discordant counts and the exact McNemar p for two aligned yes/no columns."""
    a, b = a.astype(bool), b.astype(bool)
    only_a, only_b = int((a & ~b).sum()), int((~a & b).sum())
    return {"n": len(a), "first": int(a.sum()), "second": int(b.sum()),
            "only_first": only_a, "only_second": only_b, "p_value": mcnemar_exact(only_a, only_b)}


def planned_tests(alarms, controls):
    rows = alarms[(alarms["operating_point"] == "matched") & alarms["evaluable"].astype(bool)]
    standing = rows.pivot(index="pair_id", columns=["comparison", "method"],
                          values="standing_at_action")
    lead = rows.pivot(index="pair_id", columns=["comparison", "method"], values="lead_months")
    contrasts = [((NEW, m), (OLD, m)) for m in METHODS] + [((NEW, HMM), (NEW, "BCPNN"))]
    out = []
    for one, two in contrasts:
        names = {"first_is": ", ".join(one), "second_is": ", ".join(two)}
        out.append({"outcome": "alarm standing at FDA action", **names,
                    **paired(standing[one], standing[two])})
        gap = (lead[one] - lead[two]).dropna()
        out.append({"outcome": "earlier alarm where both alarm", **names, "n": len(gap),
                    "first": int((gap > 0).sum()), "second": int((gap < 0).sum()),
                    "median_gap_months": gap.median(), "p_value": sign_test(gap)})
        for group, name in (("test_neg", "held-out negative controls that alarm"),
                            ("test_pos", "held-out positive controls found")):
            wide = controls[controls["group"] == group].pivot(
                index="pair_id", columns=["comparison", "method"], values="alarmed")
            out.append({"outcome": name, **names, **paired(wide[one], wide[two])})
    return pd.DataFrame(out)


def planted_summary(streams):
    out = []
    for (effect, method), block in streams[streams["method"].isin(METHODS)].groupby(
            ["effect", "method"]):
        wide = block.pivot(index="stream", columns="comparison", values=["detected", "delay"])
        source = block.drop_duplicates("stream").set_index("stream")["source"].reindex(wide.index)
        row = {"effect": effect, "method": method, "n": len(wide)}
        for arm, name in ((OLD, "all_drugs"), (NEW, "same_illness")):
            row[f"detected_{name}"] = wide[("detected", arm)].mean()
            row[f"delay_{name}"] = np.nanmean(wide[("delay", arm)])
        gap = wide[("detected", NEW)] - wide[("detected", OLD)]
        row["gap"], row["gap_low"], row["gap_high"] = cluster_bootstrap_mean(gap, source.to_numpy())
        out.append(row)
    return pd.DataFrame(out)


def check_published(alarms, streams):
    """The old comparison has to give the numbers already in the tables."""
    keys = ["pair_id", "method", "operating_point"]
    old = pd.read_csv(TABLES / "extended_monthly_case_alarms.csv").set_index(keys).sort_index()
    new = alarms[alarms["comparison"] == OLD].set_index(keys).sort_index()
    assert old.index.equals(new.index)
    assert np.allclose(old["lead_months"], new["lead_months"].astype(float), equal_nan=True)
    assert (old["standing_at_action"].astype(bool) == new["standing_at_action"].astype(bool)).all()
    published = pd.read_csv(TABLES / "injection.csv").set_index(["effect", "method"])["detected"]
    rerun = streams[streams["comparison"] == OLD].groupby(["effect", "method"])["detected"].mean()
    assert np.allclose(published, rerun.reindex(published.index), atol=1e-4)


def main():
    with ProcessPoolExecutor(WORKERS) as pool:
        replays = [pool.submit(replay_arm, arm) for arm in (OLD, NEW)]
        planted = [pool.submit(planted_arm, arm, fold) for arm in (OLD, NEW) for fold in (0, 1)]
        replays = [f.result() for f in replays]
        streams = pd.concat([f.result() for f in planted], ignore_index=True)
    alarms, controls, ratios, ops = (
        pd.concat([r[k] for r in replays], ignore_index=True)
        for k in ("alarms", "controls", "ratios", "ops"))
    check_published(alarms, streams)
    print("the old comparison matches the published tables")

    tests, summary = planned_tests(alarms, controls), planted_summary(streams)
    alarms.to_csv(TABLES / "illness_case_alarms.csv", index=False)
    controls.to_csv(TABLES / "illness_control_alarms.csv", index=False)
    ratios.round(4).to_csv(TABLES / "illness_ratios.csv", index=False)
    ops.round(4).to_csv(TABLES / "illness_operating_points.csv", index=False)
    tests.round(4).to_csv(TABLES / "illness_tests.csv", index=False)
    summary.round(4).to_csv(TABLES / "illness_injection.csv", index=False)

    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", 30)
    pd.set_option("display.max_colwidth", 60)
    print(tests.round(3).to_string(index=False))
    print(summary.round(3).to_string(index=False))
    negative = ratios[(ratios["group"] == "omop") & (ratios["label"] == 0)]
    print(negative.groupby("comparison", sort=False)["ratio"].agg(
        n="size", at_least_2=lambda r: int((r >= 2).sum()),
        at_least_3=lambda r: int((r >= 3).sum()), median="median").to_string())
    print(ops[(ops["operating_point"] == "matched") & ops["method"].isin(METHODS)][
        ["comparison", "method", "rule", "far_test_neg", "sens_test_pos"]].to_string(index=False))


if __name__ == "__main__":
    main()
