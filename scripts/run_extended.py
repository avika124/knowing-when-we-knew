"""Extended replays: drugs approved after 2004, a longer window, and monthly steps.

The primary experiment (run_experiment.py) covers 2004-2010 in quarters with
seven cases, several of which were already signalling when the data begins.
This script adds three replays:

    monthly            the primary cases and window, in months instead of quarters
    extended           all cases, 2004-2019, in quarters
    extended_monthly   all cases, 2004-2019, in months

The extended replays add thirty-three drug-event pairs for drugs approved in
2004 or later, whose whole reporting history lies inside the data.  Their
drugs are held out of tuning.  They came in two batches, and each list of
cases and FDA action dates was fixed before any of its report counts were
downloaded.  The second batch tests what the first suggested; the comparisons
are fixed in data/reference/ANALYSIS_PLAN.md and run by ``planned_tests``.

    python scripts/run_extended.py
"""

from __future__ import annotations

import json
import sys
import warnings
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from kwwk import hmm, plots  # noqa: E402
from kwwk.contingency import load_contingency  # noqa: E402
from kwwk.experiment import cases_for, run_analysis, standing_summary, time_alarms  # noqa: E402
from kwwk.reference import load_events  # noqa: E402
from kwwk.stats import fisher_two_sided, mcnemar_exact, sign_test  # noqa: E402

DATA = ROOT / "data" / "processed"
# the prior hazard of 2% per quarter, expressed per month
MONTHLY_PRIOR = hmm.default_params(p_shift=1 - (1 - 0.02) ** (1 / 3))

CONFIGS = [
    dict(name="monthly", tiers=("core", "stretch"), first="2004-01", last="2010-12",
         data="contingency_monthly.csv.gz", hold_out=False, start=MONTHLY_PRIOR),
    dict(name="extended", tiers=None, first="2004Q1", last="2019Q4",
         data="contingency.csv", hold_out=True, start=None),
    dict(name="extended_monthly", tiers=None, first="2004-01", last="2019-12",
         data="contingency_monthly.csv.gz", hold_out=True, start=MONTHLY_PRIOR),
]


HMM_LEVEL = "HMM (Baum-Welch, level)"


def outcome(alarms, kind, method, column="standing_at_action"):
    """One value per evaluable case for a method at an operating point."""
    rows = alarms[(alarms["operating_point"] == kind) & (alarms["method"] == method)
                  & alarms["evaluable"].astype(bool)]
    return rows.set_index("pair_id")[column]


def planned_tests(conventional_alarms, matched_alarms):
    """The comparisons fixed in data/reference/ANALYSIS_PLAN.md.

    Each is run on the second batch of cases alone, which was collected to
    test what the first batch suggested, and on all cases pooled.
    """
    meta = matched_alarms.drop_duplicates("pair_id").set_index("pair_id")
    meta = meta[meta["evaluable"].astype(bool)]
    scopes = {"second batch": meta.index[meta["batch"] == 2], "all cases": meta.index}
    rows = []
    for scope, ids in scopes.items():
        evidence = meta.loc[ids, "evidence"]
        reports, trial = evidence.index[evidence == "reports"], evidence.index[evidence == "trial"]

        # Claim 1: report-driven actions are seen first more often than trial-driven ones.
        standing = outcome(conventional_alarms, "conventional", "BCPNN").astype(bool)
        r, t = int(standing[reports].sum()), int(standing[trial].sum())
        rows.append({
            "scope": scope, "claim": "1: reports vs trial, BCPNN conventional, quarterly",
            "first": f"{r} of {len(reports)}", "second": f"{t} of {len(trial)}",
            "test": "Fisher exact", "p_value": fisher_two_sided(r, len(reports), t, len(trial)),
        })

        # Claim 2: the level-tuned HMM against each static method, monthly, matched false alarms.
        hmm = outcome(matched_alarms, "matched", HMM_LEVEL).astype(bool)
        hmm_lead = outcome(matched_alarms, "matched", HMM_LEVEL, "lead_months")
        for rival in ("BCPNN", "PRR", "GPS"):
            other = outcome(matched_alarms, "matched", rival).astype(bool)
            other_lead = outcome(matched_alarms, "matched", rival, "lead_months")
            for label, subset in (("report-driven", reports), ("all evidence", ids)):
                only_hmm = int((hmm[subset] & ~other[subset]).sum())
                only_other = int((~hmm[subset] & other[subset]).sum())
                rows.append({
                    "scope": scope,
                    "claim": f"2: HMM level vs {rival}, standing alarm, monthly matched, {label}",
                    "first": f"{int(hmm[subset].sum())} of {len(subset)}",
                    "second": f"{int(other[subset].sum())} of {len(subset)}",
                    "test": f"McNemar exact ({only_hmm} vs {only_other} discordant)",
                    "p_value": mcnemar_exact(only_hmm, only_other),
                })
                gap = (hmm_lead[subset] - other_lead[subset]).dropna()
                rows.append({
                    "scope": scope,
                    "claim": f"2: HMM level vs {rival}, lead time where both alarm, {label}",
                    "first": f"median gap {gap.median():+.1f} months" if len(gap) else "no pairs",
                    "second": f"{int((gap > 0).sum())} earlier, {int((gap < 0).sum())} later",
                    "test": "sign test", "p_value": sign_test(gap),
                })
    return pd.DataFrame(rows)


def main():
    warnings.filterwarnings("ignore", category=RuntimeWarning)
    out = ROOT / "results"
    plots.setup()
    events = load_events()
    parameters = {}
    kept = {}

    for config in CONFIGS:
        name = config["name"]
        history = load_contingency(DATA / config["data"])
        analysis = run_analysis(
            history, cases_for(config["tiers"]), config["first"], config["last"],
            hold_out_case_drugs=config["hold_out"], start=config["start"],
        )
        alarms = time_alarms(analysis)
        alarms.to_csv(out / "tables" / f"{name}_case_alarms.csv", index=False)
        analysis.ops.round(4).to_csv(out / "tables" / f"{name}_operating_points.csv", index=False)

        kept[name] = alarms
        pieces = []
        for label, block in (("all", alarms), ("first", alarms[alarms["batch"] < 2]),
                             ("second", alarms[alarms["batch"] == 2])):
            if block.empty:
                continue
            pieces.append(standing_summary(block).assign(evidence="all", cases_from=label))
            pieces.append(standing_summary(block, by="evidence").assign(cases_from=label))
        summary = pd.concat(pieces, ignore_index=True)
        summary.to_csv(out / "tables" / f"{name}_summary.csv", index=False)

        parameters[name] = {
            "window": [config["first"], config["last"]],
            "n_pairs": {k: len(v) for k, v in analysis.ids.items()},
            "evaluable_cases": sum(c["evaluable"] for c in analysis.cases),
            "baum_welch": analysis.fit.params.as_dict(),
            "baum_welch_iterations": len(analysis.fit.log_likelihood),
            "matched_thresholds": {m.label: analysis.tuned[m.key] for m in analysis.methods},
        }

        shown = alarms[alarms["evaluable"].astype(bool)]
        labels = {
            c["pair_id"]: f"{c['drug'].capitalize()}\n{events[c['event']]['label'].lower()}"
            for c in analysis.cases
        }
        plots.lead_times(shown, analysis.methods, out / "figures" / f"{name}_lead_times.png",
                         analysis.target_far, labels=labels,
                         row_height=0.95 if len(labels) < 10 else 0.8)

        matched = summary[(summary["operating_point"] == "matched") & (summary["cases_from"] == "all")]
        print(f"\n== {name}: {parameters[name]['evaluable_cases']} evaluable cases ==")
        print(matched.pivot(index="method", columns="evidence",
                            values="standing_at_action").reindex(
            [m.label for m in analysis.methods]).to_string())

    tests = planned_tests(kept["extended"], kept["extended_monthly"])
    tests.round(4).to_csv(out / "tables" / "extended_tests.csv", index=False)
    pd.set_option("display.width", 250)
    pd.set_option("display.max_colwidth", 80)
    print("\n== planned tests ==")
    print(tests.round(3).to_string(index=False))

    (out / "tables" / "extended_parameters.json").write_text(
        json.dumps(parameters, indent=2) + "\n")


if __name__ == "__main__":
    main()
