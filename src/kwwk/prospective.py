"""Walk-forward replay: every setting is learned from earlier data only.

In the main replay each score uses past reports alone, but the HMM
parameters and the matched thresholds are fitted once, on tuning controls
over the whole window.  Here nothing is fitted on data that had not arrived.
To decide whether a method alarms in period ``t``:

* the tuning pool is the tuning-half control pairs with enough reports by
  the end of ``t - 1``;
* Baum-Welch is run on that pool's sequences cut at ``t - 1``;
* each method's threshold is set so that at most the target share of the
  pool's negative controls had alarmed by ``t - 1``;
* the score at ``t`` is compared with that threshold.

``fixed_settings`` gives the same table with the settings fitted once on the
whole window, so the two can be compared under the same burn-in.
"""

from __future__ import annotations

from multiprocessing import get_context

import numpy as np
import pandas as pd

from . import hmm
from .alarm import alarm_date, eligible_scores, lead_time_months, methods, tune_threshold
from .experiment import split_ids
from .replay import run_replay, sequences

_shared = {}


def tuning_pool(counts, cutoff, case_drugs, min_drug_reports):
    """Negative and positive tuning pairs usable at ``cutoff``.

    A pair qualifies when its drug has at least ``min_drug_reports`` reports
    up to and including ``cutoff`` and is not the drug of a historical case.
    """
    past = counts[counts["period"] <= cutoff]
    ids = split_ids(past)
    exposure = past.groupby("pair_id")["n_drug"].sum()
    drug_of = past.drop_duplicates("pair_id").set_index("pair_id")["drug"]

    def usable(pair):
        return exposure[pair] >= min_drug_reports and drug_of[pair] not in case_drugs

    return [p for p in ids["tune_neg"] if usable(p)], [p for p in ids["tune_pos"] if usable(p)]


def learn(counts, cutoff, case_drugs, start, min_drug_reports):
    """Tuning pool and Baum-Welch parameters from data up to ``cutoff``."""
    negatives, positives = tuning_pool(counts, cutoff, case_drugs, min_drug_reports)
    pool = negatives + positives
    past = counts[(counts["period"] <= cutoff) & counts["pair_id"].isin(set(pool))]
    seqs = sequences(past)
    fit = hmm.baum_welch([(seqs[p][1], seqs[p][2]) for p in pool], start)
    return negatives, pool, fit


def score_rows(counts, periods, cutoff, negatives, pool, models, scored, method_list, target_far):
    """Alarms in ``periods`` for the ``scored`` pairs, thresholds tuned on data up to ``cutoff``."""
    last = max(periods)
    keep = set(pool) | set(scored)
    upto = counts[(counts["period"] <= last) & counts["pair_id"].isin(keep)]
    replay, _ = run_replay(upto, models, pool)
    rows, thresholds = [], {}
    for m in method_list:
        score = eligible_scores(replay, m.score)
        history = [c for c in score.columns if c <= cutoff]
        tau = tune_threshold(score.loc[score.index.intersection(negatives), history], target_far)
        thresholds[m.key] = tau
        block = score.loc[score.index.intersection(scored), periods]
        long = block.stack().rename("score").reset_index()
        long.columns = ["pair_id", "period", "score"]
        long["method"] = m.label
        long["threshold"] = tau
        long["alarm"] = long["score"] >= tau
        rows.append(long)
    return pd.concat(rows, ignore_index=True), thresholds


def _step(args):
    period, cutoff = args
    s = _shared
    negatives, pool, fit = learn(s["counts"], cutoff, s["case_drugs"], s["start"],
                                 s["min_drug_reports"])
    models = {"hmm_prior": s["start"], "hmm_bw": fit.params}
    rows, thresholds = score_rows(s["counts"], [period], cutoff, negatives, pool, models,
                                  s["scored"], s["methods"], s["target_far"])
    setting = {"period": period, "learned_up_to": cutoff, "tuning_negatives": len(negatives),
               "tuning_pairs": len(pool), "baum_welch_iterations": len(fit.log_likelihood),
               **fit.params.as_dict(), **{f"threshold_{k}": v for k, v in thresholds.items()}}
    return rows, setting


def window(history, cases, first, last):
    """Counts inside the replay window for the reference set and the given cases."""
    counts = history[(history["period"] >= first) & (history["period"] <= last)]
    case_ids = {c["pair_id"] for c in cases}
    return counts[(counts["group"] != "case") | counts["pair_id"].isin(case_ids)]


def walk_forward(history, cases, first, last, scored, burn_in=12, start=None,
                 min_drug_reports=100, target_far=0.10, processes=1):
    """Alarms for the ``scored`` pairs with settings re-learned before every period.

    No alarm is possible in the first ``burn_in`` periods, which only supply
    data for the first fit.  Returns ``(alarms, settings)``: one row per
    (pair, period, method), and one row per period with what was learned.
    """
    counts = window(history, cases, first, last)
    periods = sorted(counts["period"].unique())
    _shared.update(counts=counts, case_drugs={c["drug"] for c in cases},
                   start=start or hmm.default_params(), min_drug_reports=min_drug_reports,
                   scored=list(scored), methods=methods(), target_far=target_far)
    steps = [(periods[i], periods[i - 1]) for i in range(burn_in, len(periods))]
    if processes > 1:
        with get_context("fork").Pool(processes) as workers:
            results = workers.map(_step, steps, chunksize=1)
    else:
        results = [_step(step) for step in steps]
    _shared.clear()
    alarms = pd.concat([rows for rows, _ in results], ignore_index=True)
    return alarms, pd.DataFrame([setting for _, setting in results])


def fixed_settings(history, cases, first, last, scored, burn_in=12, start=None,
                   min_drug_reports=100, target_far=0.10):
    """The same table as ``walk_forward`` with settings fitted once on the whole window."""
    counts = window(history, cases, first, last)
    periods = sorted(counts["period"].unique())
    start = start or hmm.default_params()
    negatives, pool, fit = learn(counts, periods[-1], {c["drug"] for c in cases}, start,
                                 min_drug_reports)
    models = {"hmm_prior": start, "hmm_bw": fit.params}
    alarms, _ = score_rows(counts, periods[burn_in:], periods[-1], negatives, pool, models,
                           scored, methods(), target_far)
    return alarms


def case_alarms(alarms, cases):
    """First alarm, lead time and standing alarm for every case and method.

    ``standing_at_action`` asks whether the rule was met in the last complete
    period before the regulatory action, under the settings of that period.
    """
    rows = []
    for (pair, method), block in alarms.groupby(["pair_id", "method"], sort=False):
        case = next((c for c in cases if c["pair_id"] == pair), None)
        if case is None:
            continue
        block = block.sort_values("period")
        hits = block.loc[block["alarm"], "period"]
        out = {"pair_id": pair, "drug": case["drug"], "event": case["event"],
               "action_date": case["action_date"], "method": method,
               "alarm_period": None, "lead_months": np.nan,
               "before_action": False, "standing_at_action": False}
        if len(hits):
            first_hit = hits.iloc[0]
            lead = lead_time_months(first_hit, case["action_date"])
            known = block[[alarm_date(p) <= pd.Timestamp(case["action_date"])
                           for p in block["period"]]]
            out.update(alarm_period=first_hit, lead_months=round(lead, 1),
                       before_action=bool(lead > 0),
                       standing_at_action=bool(lead > 0 and len(known)
                                               and known["alarm"].iloc[-1]))
        rows.append(out)
    return pd.DataFrame(rows)


def ever_alarmed(alarms, ids):
    """Per method, the share of ``ids`` that alarm in any period."""
    block = alarms[alarms["pair_id"].isin(set(ids))]
    per_pair = block.groupby(["method", "pair_id"], sort=False)["alarm"].any()
    return per_pair.groupby("method", sort=False).mean()
