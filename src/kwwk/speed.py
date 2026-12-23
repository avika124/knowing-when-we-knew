"""Alarm timing when two methods raise the same number of false alarms.

A method that alarms more often also alarms sooner.  Here the false alarm
target of each method is swept, and methods are compared at the targets where
the same number of held-out negative controls ever alarm.  The design is fixed
in data/reference/SPEED_PLAN.md.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from .alarm import tune_threshold
from .stats import sign_test

TARGETS = np.round(np.arange(1, 161) * 0.0025, 4)


def threshold_table(peaks, targets=TARGETS):
    """Threshold for every target (rows) and period (columns).

    ``peaks[t]`` holds the highest score each tuning negative had reached
    before period t, under the settings of period t.
    """
    frames = [pd.DataFrame({"peak": p}) for p in peaks]
    return np.array([[tune_threshold(f, q) for f in frames] for q in targets])


def first_alarms(scores, thresholds):
    """Index of the first alarm, or -1, for every target (rows) and pair (columns).

    ``scores`` is pairs x periods; ``thresholds`` is targets x periods.
    """
    out = np.empty((len(thresholds), len(scores)), dtype=int)
    for i, tau in enumerate(thresholds):
        hit = scores >= tau[None, :]
        out[i] = np.where(hit.any(axis=1), hit.argmax(axis=1), -1)
    return out


def target_for(alarmed, allowed, weights=None):
    """Row of the largest target at which at most ``allowed`` controls alarm, or -1.

    ``alarmed`` is targets x controls.  With ``weights`` the controls count
    that many times, as in a bootstrap resample.
    """
    weights = np.ones(alarmed.shape[1]) if weights is None else np.asarray(weights, float)
    within = np.nonzero(alarmed @ weights <= allowed)[0]
    return int(within[-1]) if len(within) else -1


def threshold_allowing(peaks, allowed):
    """Loosest threshold at which at most ``allowed`` of the controls ever alarm."""
    peaks = np.asarray(peaks, dtype=float)
    return tune_threshold(pd.DataFrame({"peak": peaks}), (allowed + 0.5) / len(peaks))


def compare_leads(ours, theirs):
    """Earlier, tied and later counts from two arrays of lead times in months.

    NaN means the method never alarmed.  The first set of counts covers cases
    where both alarm; the ``all_`` counts add the cases only one method finds.
    """
    ours, theirs = np.asarray(ours, float), np.asarray(theirs, float)
    gap = (ours - theirs)[np.isfinite(ours) & np.isfinite(theirs)]
    every = np.nan_to_num(ours, nan=-1e9) - np.nan_to_num(theirs, nan=-1e9)
    return {
        "both_alarm": len(gap), "earlier": int((gap > 0).sum()), "tied": int((gap == 0).sum()),
        "later": int((gap < 0).sum()),
        "median_gap_months": float(np.median(gap)) if len(gap) else float("nan"),
        "sign_test_p": sign_test(gap),
        "all_earlier": int((every > 0).sum()), "all_later": int((every < 0).sum()),
        "all_sign_test_p": sign_test(every),
    }


def _drug_weights(drugs, rng):
    """How often each item is drawn when whole drugs are resampled."""
    labels, index = np.unique(np.asarray(drugs), return_inverse=True)
    return np.bincount(rng.integers(len(labels), size=len(labels)), minlength=len(labels))[index]


def bootstrap_net_earlier(ours, theirs, control_drugs, case_drugs, share, n_boot=2000, seed=0):
    """95% interval for (earlier - later) cases where both alarm.

    ``ours`` and ``theirs`` are (alarmed, leads) pairs, targets x controls and
    targets x cases.  Every resample lines the methods up again, at the same
    share of false alarms.
    """
    rng = np.random.default_rng(seed)
    net = np.empty(n_boot)
    for i in range(n_boot):
        controls, cases = _drug_weights(control_drugs, rng), _drug_weights(case_drugs, rng)
        rows = [target_for(alarmed, share * controls.sum(), controls)
                for alarmed, _ in (ours, theirs)]
        if min(rows) < 0:
            net[i] = np.nan
            continue
        gap = ours[1][rows[0]] - theirs[1][rows[1]]
        net[i] = (np.sign(np.nan_to_num(gap)) * cases).sum()
    return tuple(float(x) for x in np.nanquantile(net, [0.025, 0.975]))
