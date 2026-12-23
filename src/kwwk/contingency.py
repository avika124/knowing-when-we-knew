"""Quarterly 2x2 contingency tables from daily openFDA report counts.

For a (drug, event) pair and a quarter:

    a = reports mentioning both the drug and the event
    b = reports with the drug but not the event
    c = reports with the event but not the drug
    d = reports with neither

The API gives three marginal series plus the joint one, so the table is stored
as (a, n_drug, n_event, n_total) and b, c, d are derived.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def period_of(yyyymmdd, freq="Q"):
    """Label of the quarter ("2007Q2") or month ("2007-05") a day falls in."""
    year, month = int(yyyymmdd[:4]), int(yyyymmdd[4:6])
    if freq == "M":
        return f"{year}-{month:02d}"
    return f"{year}Q{(month - 1) // 3 + 1}"


def period_range(first, last, freq="Q"):
    """All period labels from ``first`` to ``last`` inclusive.

    Both label styles sort the same way as strings and as dates, which the
    replay relies on when it cuts the data at a period.
    """
    if freq == "M":
        return [str(p) for p in pd.period_range(first, last, freq="M")]
    return [str(p) for p in pd.period_range(first, last, freq="Q")]


def period_end(label):
    """Last calendar day of a period; its data is complete after that day."""
    return pd.Period(label).end_time.normalize()


def to_periods(daily_counts, periods, freq="Q"):
    """Aggregate ``{YYYYMMDD: n}`` into a list aligned with ``periods``."""
    totals = dict.fromkeys(periods, 0)
    for day, n in daily_counts.items():
        label = period_of(day, freq)
        if label in totals:
            totals[label] += n
    return [totals[label] for label in periods]


# The main analysis is quarterly; these names keep that code readable.
def quarter_of(yyyymmdd):
    return period_of(yyyymmdd, "Q")


def quarter_range(first, last):
    return period_range(first, last, "Q")


quarter_end = period_end


def to_quarterly(daily_counts, quarters):
    return to_periods(daily_counts, quarters, "Q")


def add_cells(df):
    """Add b, c, d columns to a frame holding a, n_drug, n_event, n_total."""
    out = df.copy()
    out["b"] = out["n_drug"] - out["a"]
    out["c"] = out["n_event"] - out["a"]
    out["d"] = out["n_total"] - out["n_drug"] - out["n_event"] + out["a"]
    return out


def adjust_background(df):
    """Scale the event rate of the reports without the drug by ``background_factor``.

    Only c moves (d takes up the difference), so the drug's own counts and the
    number of reports stay as they are.  Tables without the column are returned
    unchanged.
    """
    if "background_factor" not in df:
        return df
    out = df.copy()
    others = out["n_total"] - out["n_drug"]
    c = (out["n_event"] - out["a"]) * out["background_factor"].fillna(1.0)
    out["n_event"] = out["a"] + np.minimum(c, others)
    return out


def cumulative(df):
    """Cumulative counts per pair: the database as it stood at each quarter end."""
    cols = ["a", "n_drug", "n_event", "n_total"]
    out = df.sort_values(["pair_id", "period"]).copy()
    out[cols] = out.groupby("pair_id")[cols].cumsum()
    return out


def load_contingency(path, first=None, last=None):
    # Quarter labels are compared as strings here and throughout the replay.
    # The "YYYYQn" layout has a fixed-width year first and n in 1-4, so
    # lexicographic order is the same as chronological order; this is the
    # cut-off that enforces the no-look-ahead window, so the ordering matters.
    df = pd.read_csv(path)
    if first:
        df = df[df["period"] >= first]
    if last:
        df = df[df["period"] <= last]
    return df.sort_values(["pair_id", "period"]).reset_index(drop=True)
