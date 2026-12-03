"""CUSUM: the classical sequential test, as a simpler rival to the HMM.

CUSUM (Page, 1954) tracks the running evidence for "the rate has gone up"
and forgets evidence against it:

    S_t = max(0, S_{t-1} + log [ P(a_t | elevated) / P(a_t | normal) ])

It alarms when S_t reaches a threshold h.  The two hypotheses here are the
same negative-binomial emissions the HMM uses with its prior parameters, so
the comparison isolates what the HMM adds: a prior over when the change
happens and a posterior probability instead of a raw evidence sum.

Resetting at zero is what lets CUSUM ignore a long quiet history, which a
cumulative disproportionality score cannot do.
"""

from __future__ import annotations

import numpy as np

from .hmm import nb_logpmf


def cusum_statistic(a, expected, rho_normal=1.0, rho_elevated=2.0, k=4.0):
    """CUSUM path S_1..S_T for one pair.  Periods without exposure leave it unchanged."""
    a = np.asarray(a, dtype=float)
    expected = np.asarray(expected, dtype=float)
    step = nb_logpmf(a, rho_elevated * expected, k) - nb_logpmf(a, rho_normal * expected, k)
    step = np.where(expected > 0, step, 0.0)
    out = np.empty(len(a))
    running = 0.0
    for t, increment in enumerate(step):
        running = max(0.0, running + increment)
        out[t] = running
    return out
