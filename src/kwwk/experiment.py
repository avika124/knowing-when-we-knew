"""Shared steps of the replay experiment: pair selection, splits, HMM fitting."""

from __future__ import annotations

from types import SimpleNamespace

import pandas as pd

from . import hmm
from .alarm import methods
from .contingency import period_end
from .evaluate import case_table, operating_points
from .reference import load_cases, pair_id
from .replay import run_replay, sequences


def select_pairs(history, first, last, min_drug_reports, case_ids=None):
    """Counts inside the replay window, dropping low-exposure control pairs.

    Historical cases are always kept; ``case_ids`` restricts them to the ones
    an analysis evaluates.  Returns the counts and the number of control
    pairs that were dropped.
    """
    counts = history[(history["period"] >= first) & (history["period"] <= last)]
    is_case = counts["group"] == "case"
    if case_ids is not None:
        counts = counts[~is_case | counts["pair_id"].isin(set(case_ids))]
        is_case = counts["group"] == "case"
    exposure = counts.groupby("pair_id")["n_drug"].sum()
    enough = counts["pair_id"].map(exposure >= min_drug_reports)
    n_dropped = counts.loc[~enough & (counts["group"] == "omop"), "pair_id"].nunique()
    return counts[is_case | enough], int(n_dropped)


def split_ids(counts, group="omop", swap=False):
    """Pair ids of the reference set by split and label: tune_neg, tune_pos, test_neg, test_pos.

    ``swap`` exchanges the two halves, so that the pairs normally used for
    tuning are held out and the reverse.  Running an analysis both ways scores
    every control pair out of sample exactly once (two-fold cross-fitting).
    """
    meta = counts.drop_duplicates("pair_id").set_index("pair_id")
    ref = meta[meta["group"] == group]
    role = {"tune": "test", "test": "tune"} if swap else {"tune": "tune", "test": "test"}
    return {
        f"{role[split]}_{'pos' if label else 'neg'}":
            list(ref.index[(ref["split"] == split) & (ref["label"] == label)])
        for split in ("tune", "test") for label in (0, 1)
    }


def fit_hmms(counts, tune_pool, start=None):
    """The two HMM parameter sets: priors, and Baum-Welch on the unlabelled tuning pool.

    Returns ``(models, fit, train)`` where ``train`` is the list of sequences
    Baum-Welch saw.
    """
    seqs = sequences(counts)
    prior = start or hmm.default_params()
    train = [(seqs[p][1], seqs[p][2]) for p in tune_pool]
    fit = hmm.baum_welch(train, prior)
    return {"hmm_prior": prior, "hmm_bw": fit.params}, fit, train


def cases_for(tiers=None):
    """Historical cases with their pair id attached, optionally limited to some tiers."""
    out = []
    for case in load_cases():
        if tiers is None or case.get("tier") in tiers:
            out.append(dict(case, pair_id=pair_id(case["drug"], case["event"])))
    return out


def run_analysis(history, cases, first, last, min_drug_reports=100, target_far=0.10,
                 hold_out_case_drugs=False, start=None, extra_counts=None, swap=False):
    """One complete replay: select pairs, fit the HMMs, score, tune and time the alarms.

    ``hold_out_case_drugs`` removes every control pair whose drug is one of the
    cases from the tuning pool, so that a case is never evaluated with
    thresholds or HMM parameters that its own drug helped to set.
    """
    counts, n_dropped = select_pairs(history, first, last, min_drug_reports,
                                     case_ids=[c["pair_id"] for c in cases])
    if extra_counts is not None:
        counts = pd.concat([counts, extra_counts], ignore_index=True)
    ids = split_ids(counts, swap=swap)
    if hold_out_case_drugs:
        drug_of = counts.drop_duplicates("pair_id").set_index("pair_id")["drug"]
        case_drugs = {c["drug"] for c in cases}
        for key in ("tune_neg", "tune_pos"):
            ids[key] = [p for p in ids[key] if drug_of[p] not in case_drugs]
    pool = ids["tune_neg"] + ids["tune_pos"]

    models, fit, train = fit_hmms(counts, pool, start=start)
    replay, _ = run_replay(counts, models, pool)
    method_list = methods()
    ops, tuned = operating_points(replay, method_list, ids, target_far)

    cases = [dict(c) for c in cases]
    for case in cases:
        action = pd.Timestamp(case["action_date"])
        # an alarm needs at least one complete period before the action
        case["evaluable"] = bool(period_end(first) < action <= period_end(last))
    return SimpleNamespace(
        counts=counts, n_dropped=n_dropped, ids=ids, pool=pool, models=models, fit=fit,
        train=train, replay=replay, methods=method_list, ops=ops, tuned=tuned, cases=cases,
        first=first, last=last, target_far=target_far,
    )


def time_alarms(analysis, extra_cases=()):
    """Alarm period and lead time for every case of an analysis."""
    cases = list(analysis.cases) + list(extra_cases)
    alarms = case_table(analysis.replay, analysis.methods, cases, analysis.tuned, analysis.first)
    lookup = {c["pair_id"]: c for c in cases}
    for column in ("evaluable", "tier", "evidence", "batch"):
        alarms[column] = alarms["pair_id"].map(lambda p: lookup[p].get(column))
    return alarms


def standing_summary(alarms, by=None):
    """Per method: how many evaluable cases had an alarm before, and standing at, the action."""
    rows = alarms[alarms["evaluable"].astype(bool)]
    keys = ["operating_point", "method"] + ([by] if by else [])
    out = rows.groupby(keys, sort=False).agg(
        cases=("pair_id", "nunique"),
        alarm_before_action=("before_action", "sum"),
        standing_at_action=("standing_at_action", "sum"),
    ).reset_index()
    return out
