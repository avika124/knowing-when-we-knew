"""Does the HMM still alarm first when every method raises the same false alarms?

Runs the planned analysis in data/reference/SPEED_PLAN.md.  Scores are
recomputed with the monthly settings that run_prospective.py learned, so
Baum-Welch does not have to be repeated.

    python scripts/run_speed.py
"""

from __future__ import annotations

import sys
import warnings
from multiprocessing import get_context
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from run_prospective import BURN_IN, FIRST, HMM_LEVEL, LAST, MONTHLY_PRIOR  # noqa: E402

from kwwk import hmm, prospective, speed  # noqa: E402
from kwwk.alarm import MIN_CASES, lead_time_months  # noqa: E402
from kwwk.contingency import load_contingency, period_end  # noqa: E402
from kwwk.experiment import cases_for, select_pairs, split_ids  # noqa: E402
from kwwk.replay import gps_by_quarter, sequences, static_scores  # noqa: E402

TABLES = ROOT / "results" / "tables"
RIVALS = ("BCPNN", "PRR", "GPS")
STATIC = {"BCPNN": "ic025", "PRR": "prr_lower"}
PRIMARY, LOW, HIGH = 11, 6, 23
PROCESSES = 6
data = {}   # filled in main and inherited by the workers


def params_from(row):
    return hmm.HMMParams(
        pi=[1 - row["pi_risky"], row["pi_risky"]],
        A=[[1 - row["p_safe_to_risky"], row["p_safe_to_risky"]],
           [row["p_risky_to_safe"], 1 - row["p_risky_to_safe"]]],
        rho=[row["rho_safe"], row["rho_risky"]], k=[row["k_safe"], row["k_risky"]])


def eligible(values, pairs):
    """Scores with periods before the third joint report set to -inf."""
    values = np.asarray(values, dtype=float)
    enough = data["cum_a"].loc[pairs].to_numpy()[:, :values.shape[1]] >= MIN_CASES
    return np.where(np.isnan(values) | ~enough, -np.inf, values)


def level_scores(pairs, params, stop):
    """HMM level score for ``pairs`` over the first ``stop`` periods."""
    seqs = data["seqs"]
    return eligible([hmm.detection_level(seqs[p][1][:stop], seqs[p][2][:stop], params)
                     for p in pairs], pairs)


def level_step(step):
    """Peak of every tuning negative before period i, and every scored pair at period i."""
    i, params, negatives = step
    return (level_scores(negatives, params, i).max(axis=1),
            level_scores(data["scored"], params, i + 1)[:, i])


def gps_step(step):
    """GPS scores for every period that shares one tuning pool."""
    pool, negatives, indices = step
    periods, static = data["periods"], data["static"]
    keep = set(pool) | set(negatives) | set(data["scored"])
    block = static[static["pair_id"].isin(keep) & (static["period"] <= periods[max(indices)])]
    wide = gps_by_quarter(block, set(pool))[0].pivot(
        index="pair_id", columns="period", values="eb05")
    neg = eligible(wide.loc[negatives], negatives)
    held = eligible(wide.loc[data["scored"]], data["scored"])
    return [(i, neg[:, :i].max(axis=1), held[:, i]) for i in indices]


def walk_forward(counts, case_drugs, settings):
    """Per method: tuning peaks per period, and the held-out scores (pairs x periods)."""
    periods, scored = data["periods"], data["scored"]
    steps, pools = [], {}
    for i in range(BURN_IN, len(periods)):
        negatives, positives = prospective.tuning_pool(counts, periods[i - 1], case_drugs, 100)
        row = settings.loc[periods[i]]
        assert len(negatives) == row["tuning_negatives"]
        steps.append((i, params_from(row), negatives))
        pools.setdefault(tuple(negatives + positives), (negatives, []))[1].append(i)
    out = {}
    for method, column in STATIC.items():
        wide = data["static"].pivot(index="pair_id", columns="period", values=column)
        out[method] = (
            [eligible(wide.loc[n], n)[:, :i].max(axis=1) for i, _, n in steps],
            eligible(wide.loc[scored], scored)[:, BURN_IN:])
    # the longest histories first, so that no worker is left with a long one at the end
    order = sorted(range(len(steps)), key=lambda j: -steps[j][0])
    with get_context("fork").Pool(PROCESSES) as workers:
        gps = workers.map_async(gps_step, [(p, n, ix) for p, (n, ix) in pools.items()], 1)
        levels = workers.map(level_step, [steps[j] for j in order], chunksize=1)
        gps = sorted((r for block in gps.get() for r in block), key=lambda r: r[0])
    levels = [r for _, r in sorted(zip(order, levels), key=lambda x: x[0])]
    out[HMM_LEVEL] = ([p for p, _ in levels], np.column_stack([s for _, s in levels]))
    out["GPS"] = ([p for _, p, _ in gps], np.column_stack([s for _, _, s in gps]))
    return out


def whole_window(counts, case_drugs):
    """The same with one setting for every period, fitted on the whole window."""
    periods, scored = data["periods"], data["scored"]
    negatives, pool, fit = prospective.learn(counts, periods[-1], case_drugs, MONTHLY_PRIOR, 100)
    gps = gps_by_quarter(data["static"], set(pool))[0].pivot(
        index="pair_id", columns="period", values="eb05")
    out = {}
    for method in (HMM_LEVEL,) + RIVALS:
        if method == HMM_LEVEL:
            def score(pairs):
                return level_scores(pairs, fit.params, len(periods))
        else:
            wide = gps if method == "GPS" else data["static"].pivot(
                index="pair_id", columns="period", values=STATIC[method])

            def score(pairs, wide=wide):
                return eligible(wide.loc[pairs], pairs)
        out[method] = ([score(negatives).max(axis=1)], score(scored)[:, BURN_IN:])
    return out


def sweep(scores, controls, cases):
    """First alarms on the controls and lead times on the cases, for every target."""
    peaks, held = scores
    thresholds = speed.threshold_table(peaks) * np.ones(held.shape[1])
    first = speed.first_alarms(held, thresholds)
    months = data["periods"][BURN_IN:]
    lead = np.array([[lead_time_months(m, c["action_date"]) for m in months] for c in cases])
    at = {p: j for j, p in enumerate(data["scored"])}
    hits = first[:, [at[c["pair_id"]] for c in cases]]
    return {"controls": first[:, [at[p] for p in controls]],
            "leads": np.where(hits >= 0, lead[np.arange(len(cases)), hits], np.nan),
            "first": first, "held": held, "thresholds": thresholds}


def pair_table(result, controls, cases):
    """Every scored pair at the primary line-up: first alarm and months in alarm."""
    months = data["periods"][BURN_IN:]
    lead = {c["pair_id"]: i for i, c in enumerate(cases)}
    out = []
    for method, r in result.items():
        row = speed.target_for(r["controls"] >= 0, PRIMARY)
        in_alarm = (r["held"] >= r["thresholds"][row]).sum(axis=1)
        for j, pair in enumerate(data["scored"]):
            k = r["first"][row, j]
            out.append({
                "method": method, "pair_id": pair, "case": pair in lead,
                "first_alarm": months[k] if k >= 0 else None, "months_in_alarm": int(in_alarm[j]),
                "lead_months": r["leads"][row, lead[pair]] if pair in lead else np.nan})
    return pd.DataFrame(out)


def check_published(result, controls, cases):
    """At a target of 10% the sweep has to give the published walk-forward run."""
    row = int(np.flatnonzero(speed.TARGETS == 0.10)[0])
    old = pd.read_csv(TABLES / "prospective_case_alarms.csv")
    old = old[old["settings"] == "walk-forward"].pivot(
        index="pair_id", columns="method", values="lead_months")
    alarmed = pd.read_csv(TABLES / "prospective_control_alarms.csv")
    alarmed = alarmed[alarmed["settings"] == "walk-forward"].pivot(
        index="pair_id", columns="method", values="alarmed")
    for method, r in result.items():
        assert np.allclose(np.round(r["leads"][row], 1), equal_nan=True, atol=0.051,
                           b=old.loc[[c["pair_id"] for c in cases], method]), method
        assert ((r["controls"][row] >= 0) == alarmed.loc[controls, method].astype(bool)).all(), method


def main():
    warnings.filterwarnings("ignore", category=RuntimeWarning)
    history = load_contingency(ROOT / "data" / "processed" / "contingency_monthly.csv.gz")
    every_case = cases_for()
    cases = [c for c in every_case
             if period_end(FIRST) < pd.Timestamp(c["action_date"]) <= period_end(LAST)]
    selected, _ = select_pairs(history, FIRST, LAST, 100, case_ids=[c["pair_id"] for c in every_case])
    controls = split_ids(selected)["test_neg"]
    counts = prospective.window(history, every_case, FIRST, LAST)
    case_drugs = {c["drug"] for c in every_case}
    static = static_scores(counts)
    data.update(periods=sorted(counts["period"].unique()), static=static, seqs=sequences(counts),
                scored=controls + [c["pair_id"] for c in cases],
                cum_a=static.pivot(index="pair_id", columns="period", values="cum_a"))
    settings = pd.read_csv(TABLES / "prospective_settings.csv").set_index("period")

    drug_of = counts.drop_duplicates("pair_id").set_index("pair_id")["drug"]
    control_drugs, own_drugs = drug_of[controls].to_numpy(), [c["drug"] for c in cases]
    rows, intervals, pairs = [], [], []
    for name, scores in (("walk-forward", walk_forward(counts, case_drugs, settings)),
                         ("whole window", whole_window(counts, case_drugs))):
        result = {m: sweep(s, controls, cases) for m, s in scores.items()}
        if name == "walk-forward":
            check_published(result, controls, cases)
            print("a target of 10% gives the published walk-forward run")
        pairs.append(pair_table(result, controls, cases).assign(settings=name))
        for rival in RIVALS:
            ours, theirs = result[HMM_LEVEL], result[rival]
            for n in range(LOW, HIGH + 1):
                i, j = (speed.target_for(r["controls"] >= 0, n) for r in (ours, theirs))
                rows.append({
                    "settings": name, "rival": rival, "allowed_false_alarms": n,
                    "hmm_false_alarms": int((ours["controls"][i] >= 0).sum()),
                    "rival_false_alarms": int((theirs["controls"][j] >= 0).sum()),
                    "hmm_target": speed.TARGETS[i], "rival_target": speed.TARGETS[j],
                    **speed.compare_leads(ours["leads"][i], theirs["leads"][j]),
                    **{f"{who}_median_false_alarm": data["periods"][BURN_IN + int(np.median(
                        r["controls"][k][r["controls"][k] >= 0]))]
                       for who, r, k in (("hmm", ours, i), ("rival", theirs, j))},
                })
            low, high = speed.bootstrap_net_earlier(
                *((r["controls"] >= 0, r["leads"]) for r in (ours, theirs)),
                control_drugs, own_drugs, PRIMARY / len(controls))
            intervals.append({"settings": name, "rival": rival, "net_low": low, "net_high": high})

    table = pd.DataFrame(rows).round(4)
    table.to_csv(TABLES / "speed_tests.csv", index=False)
    pd.concat(pairs).round(2).to_csv(TABLES / "speed_pairs.csv", index=False)
    intervals = pd.DataFrame(intervals)
    intervals.to_csv(TABLES / "speed_intervals.csv", index=False)

    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", 30)
    print(table[table["allowed_false_alarms"] == PRIMARY].merge(intervals).to_string(index=False))
    shown = table[(table["rival"] == "BCPNN")][
        ["settings", "allowed_false_alarms", "hmm_false_alarms", "rival_false_alarms",
         "both_alarm", "earlier", "tied", "later", "median_gap_months", "sign_test_p",
         "all_earlier", "all_later", "all_sign_test_p"]]
    print(shown.to_string(index=False))


if __name__ == "__main__":
    main()
