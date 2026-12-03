"""Build the figures of the final report from the tables in results/.

    python report/make_figures.py

The README figures are sized for a web page.  These are redrawn at the column
width of the AAAI format so that the type stays legible in print.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from kwwk import plots  # noqa: E402
from kwwk.alarm import methods  # noqa: E402
from kwwk.contingency import period_end  # noqa: E402

TABLES = ROOT / "results" / "tables"
OUT = Path(__file__).resolve().parent / "figures"
COLUMN = 3.3   # inches, one AAAI column
NO_DATE = {"CreationDate": None}   # keeps the PDFs identical from run to run


def setup():
    plots.setup()
    plt.rcParams.update({"font.size": 7.5, "axes.titlesize": 8, "axes.labelsize": 7.5,
                         "xtick.labelsize": 7, "ytick.labelsize": 7, "legend.fontsize": 6.8,
                         "lines.linewidth": 1.4, "savefig.dpi": 300,
                         "pdf.fonttype": 42, "ps.fonttype": 42})   # embed TrueType fonts


def belief_figure():
    """Rosiglitazone: counts against expectation, and the HMM belief state."""
    traj = pd.read_csv(TABLES / "case_trajectories.csv")
    traj = traj[traj["pair_id"] == "rosiglitazone__acute_mi"].sort_values("period")
    dates = pd.to_datetime([period_end(p) for p in traj["period"]])
    action = pd.Timestamp("2007-05-21")
    fig, axes = plt.subplots(2, 1, figsize=(COLUMN, 3.5), sharex=True,
                             gridspec_kw={"hspace": 0.62})
    ax = axes[0]
    ax.plot(dates, traj["a"], color=plots.DATA_A, marker="o", ms=2, label="observed")
    ax.plot(dates, traj["expected"], color=plots.INK_2, label="expected")
    ax.set_yscale("log")
    ax.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:g}"))
    ax.set_title("Rosiglitazone reports mentioning MI, per quarter")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.08), ncol=2)
    ax = axes[1]
    ax.plot(dates, traj["hmm_prior_belief"], color=plots.COLORS["hmm_prior"], label="prior parameters")
    ax.plot(dates, traj["hmm_bw_belief"], color=plots.COLORS["hmm_bw"], label="Baum-Welch")
    ax.plot(dates, traj["hmm_bw_smoothed"], color=plots.COLORS["hmm_bw"], linewidth=1,
            linestyle=(0, (1, 2)), label="Baum-Welch, smoothed")
    ax.axhline(0.5, color=plots.REFERENCE, linewidth=0.8)
    ax.set_ylim(-0.03, 1.03)
    ax.set_title("Belief state  P(risky | reports so far)")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=3, columnspacing=1.0,
              handlelength=1.6)
    for ax in axes:
        ax.axvline(action, color=plots.INK, linewidth=0.8)
    axes[0].annotate("FDA alert", xy=(action, 1.0), xycoords=("data", "axes fraction"),
                     xytext=(-3, -8), textcoords="offset points", fontsize=6.5, ha="right")
    fig.savefig(OUT / "belief.pdf", metadata=NO_DATE)
    plt.close(fig)


def injection_figure():
    """Detection rate and delay against the size of a signal planted in real controls."""
    result = pd.read_csv(TABLES / "injection.csv")
    keep = ["PRR", "BCPNN", "GPS", "CUSUM", "HMM (Baum-Welch)", "HMM (Baum-Welch, level)"]
    lookup = {m.label: m for m in methods()}
    fig, axes = plt.subplots(1, 2, figsize=(2 * COLUMN + 0.3, 2.3), gridspec_kw={"wspace": 0.22})
    panels = [("detected", "Planted signals detected"), ("mean_delay", "Quarters from onset to alarm")]
    for ax, (column, title) in zip(axes, panels):
        for label in keep:
            m = lookup[label]
            block = result[result["method"] == label].sort_values("effect")
            level = m.key.endswith("_level")
            ax.plot(block["effect"] - 1, block[column], color=plots.COLORS[m.family],
                    label=label.replace("HMM (Baum-Welch, level)", "HMM, level-tuned")
                    .replace("HMM (Baum-Welch)", "HMM, belief-tuned"),
                    linestyle=(0, (1, 1.6)) if level else "-", marker="D" if level else "o",
                    ms=3.2, mec=plots.SURFACE, mew=0.6)
        ax.set_xscale("log")
        ticks = sorted(result["effect"].unique() - 1)
        ax.set_xticks(ticks, [f"+{t:g}" for t in ticks])
        ax.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
        ax.set_xlabel("Planted rise in the reporting ratio")
        ax.set_title(title)
    axes[0].yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0, decimals=0))
    axes[0].set_ylim(0, 1)
    axes[1].legend(loc="upper left", bbox_to_anchor=(1.02, 1.0), borderaxespad=0)
    fig.savefig(OUT / "injection.pdf", metadata=NO_DATE)
    plt.close(fig)


def decision_figure():
    """Optimal belief threshold against the cost of a false alarm."""
    table = pd.read_csv(TABLES / "decision_thresholds.csv")
    table = table[table["parameters"] == "Baum-Welch"]
    ramp = ["#86b6ef", "#2a78d6", "#104281"]
    fig, ax = plt.subplots(figsize=(COLUMN, 2.1))
    for color, (expected, rows) in zip(ramp, table.groupby("expected_per_quarter")):
        ax.plot(rows["cost_ratio"], rows["optimal_threshold"], color=color,
                label=f"{expected:g} expected reports per quarter")
    ax.axhline(0.5, color=plots.REFERENCE, linewidth=0.8)
    ax.set_xscale("log", base=2)
    ax.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:g}"))
    ax.set_ylim(0, 1)
    ax.set_xlabel("Cost of a false alarm, in quarters of undetected risk")
    ax.set_ylabel("Optimal belief threshold")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=3, columnspacing=1.0,
              handlelength=1.6)
    fig.savefig(OUT / "decision.pdf", metadata=NO_DATE)
    plt.close(fig)


if __name__ == "__main__":
    setup()
    OUT.mkdir(exist_ok=True)
    belief_figure()
    injection_figure()
    decision_figure()
    print(f"wrote figures to {OUT}")
