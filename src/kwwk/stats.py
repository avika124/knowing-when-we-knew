"""Small exact tests and bootstrap intervals for paired comparisons."""

from __future__ import annotations

import numpy as np
from scipy.stats import binom, fisher_exact


def mcnemar_exact(only_first, only_second):
    """Exact two-sided McNemar test from the two discordant counts.

    Two methods are scored on the same cases.  Cases where they agree carry
    no information about which is better; under the null each discordant case
    is equally likely to favour either method, so the smaller count is
    binomial with p = 1/2.
    """
    n = only_first + only_second
    if n == 0:
        return 1.0
    return float(min(1.0, 2 * binom.cdf(min(only_first, only_second), n, 0.5)))


def fisher_two_sided(hits_a, n_a, hits_b, n_b):
    """Fisher's exact test for a difference between two proportions."""
    table = [[hits_a, n_a - hits_a], [hits_b, n_b - hits_b]]
    return float(fisher_exact(table, alternative="two-sided")[1])


def sign_test(differences):
    """Exact two-sided sign test that paired differences centre on zero (ties dropped)."""
    d = np.asarray(differences, dtype=float)
    d = d[np.isfinite(d) & (d != 0)]
    if len(d) == 0:
        return 1.0
    return mcnemar_exact(int((d > 0).sum()), int((d < 0).sum()))


def cluster_bootstrap_mean(values, clusters, n_boot=4000, level=0.95, seed=0):
    """Mean of ``values`` with a bootstrap interval that resamples whole clusters.

    Used for paired differences between two methods measured on the same
    items, where items sharing a cluster (a source control pair, a drug) are
    not independent.  NaNs are ignored within a resample.
    """
    values = np.asarray(values, dtype=float)
    clusters = np.asarray(clusters)
    labels, index = np.unique(clusters, return_inverse=True)
    sums = np.zeros(len(labels))
    counts = np.zeros(len(labels))
    ok = np.isfinite(values)
    np.add.at(sums, index[ok], values[ok])
    np.add.at(counts, index[ok], 1.0)
    rng = np.random.default_rng(seed)
    draw = rng.integers(len(labels), size=(n_boot, len(labels)))
    means = sums[draw].sum(axis=1) / np.maximum(counts[draw].sum(axis=1), 1.0)
    tail = (1 - level) / 2
    point = float(sums.sum() / max(counts.sum(), 1.0))
    return point, float(np.quantile(means, tail)), float(np.quantile(means, 1 - tail))
