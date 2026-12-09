"""Regenerate Figures 1 and 3 from frozen public and synthetic counts."""
import argparse
from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import fisher_exact

OUT = Path(__file__).resolve().parent
ROOT = OUT.parents[2]
sys.path.insert(0, str(ROOT / "experiments"))
from bat_power import ALPHA, detection_floor, pi_plan

plt.rcParams.update({
    "font.family": "Times New Roman", "font.size": 10.5, "axes.spines.top": False,
    "axes.spines.right": False, "pdf.fonttype": 42, "svg.fonttype": "none",
})
BLUE, ORANGE, SHADE, DARK = "#0A76C2", "#C25205", "#D3E9F5", "#001B5C"


def export(fig, name):
    for ext in ("pdf", "svg", "png"):
        fig.savefig(OUT / f"{name}.{ext}", dpi=600)
    plt.close(fig)


def fig_floors():
    floors = pd.read_csv(Path(__file__).with_name("floors_vs_prevalence.csv"))
    prev = pd.read_csv(ROOT / "results/p10_prevalence/prevalence_bounds.csv")
    segments = pd.read_csv(ROOT / "results/p10_multicriterion/per_segment.csv")
    low = prev.loc[prev.dataset == "ALL", "structural_only"].min() / len(segments)
    high = segments["class"].eq("structural").mean()
    y = np.arange(len(floors))
    fig, ax = plt.subplots(figsize=(6.1, 3.33), layout="constrained")
    ax.barh(y, floors.floor, height=.59, color=BLUE, label="Floor (VAR-residual audit)")
    ax.axvspan(low, high, color=SHADE, label="Pooled prevalence (event classifications)", zorder=0)
    ax.plot(floors.prevalence, y, "o", color=ORANGE, label="Strict prevalence (KS classifications)", zorder=4, clip_on=False)
    ax.set(yticks=y, yticklabels=[f"{d} ({m})" for d, m in zip(floors.dataset, floors.m)],
           xlim=(-.025, 1.00), xlabel="Probability (audit floor or classified-event share)",
           ylabel="Audit benchmark (labelled segments)")
    ax.legend(frameon=False, fontsize=9, loc="lower right")
    export(fig, "fig1_floors_vs_prevalence")


def fig_confirmation():
    routes = pd.read_csv((ROOT / "work/v3_rootcause/confirmatory_bat_results.csv" if (ROOT / "work/v3_rootcause").exists()
                          else ROOT / "results/master/confirmatory_bat_results.csv")).set_index("route")
    pairs = [("v2 oracle vs BAT marginal", "v2 oracle / marginal"),
             ("v2 oracle vs fixed channel 0", "v2 oracle / fixed channel"),
             ("fixed channel 0 vs BAT marginal", "v2 fixed channel / marginal"),
             ("v3 conditional vs BAT marginal", "v3 conditional / marginal")]
    fig, ax = plt.subplots(figsize=(6.1, 1.95), layout="constrained")
    ax.axvline(0, color="0.4", ls=":", lw=1)
    ax.axvline(5, color=ORANGE, ls="--", lw=1)
    for y, (route, _) in enumerate(pairs):
        r = routes.loc[route]
        ax.plot([100*r.lo, 100*r.hi], [y, y], lw=2, color=BLUE)
        ax.plot(100*r.gain, y, "o", color=DARK, ms=5)
        verdict = {"SUPPORTED_ON_INDEPENDENT_TEST": "Supported", "VALID_BUT_EXCLUDED": "Excluded"}[r.status]
        ax.text(27, y, verdict, va="center", fontsize=10)
    ax.set(ylim=(3.5, -.5), yticks=range(4), yticklabels=[pair[1] for pair in pairs],
           xlim=(-11, 40), xticks=[-10, 0, 5, 10, 20, 25],
           xlabel="Detector-exclusive gain (percentage points)")
    export(fig, "fig_confirmation")


def fig_verdicts():
    cells = pd.read_csv(ROOT / "results/master/cells.csv")
    families = cells.family.drop_duplicates()
    verdicts = ("excluded", "undecided", "supported")
    admitted = cells[cells.reportable]
    counts = pd.crosstab(admitted.family, admitted.verdict).reindex(
        index=families, columns=verdicts, fill_value=0)
    y = np.arange(len(counts))
    fig, ax = plt.subplots(figsize=(6.1, 2.65), layout="constrained")
    offset = np.zeros(len(counts))
    for verdict, color in zip(verdicts, (BLUE, "#A9D9F4", "#B8DCAA")):
        count = counts[verdict].to_numpy()
        ax.barh(y, count, left=offset, height=.56, color=color, edgecolor=DARK,
                linewidth=.6, label=verdict.capitalize())
        for row, left, width in zip(y, offset, count):
            if width:
                ax.text(left+width/2, row, str(width), ha="center", va="center",
                        color="white" if verdict=="excluded" else DARK)
        offset += count
    limit = int(offset.max())
    ax.set(yticks=y, yticklabels=counts.index, xlim=(0,limit+.1), xticks=range(limit+1),
           xlabel="Admitted detector comparisons", ylim=(len(y)-.4,-.6))
    ax.legend(loc="upper center", bbox_to_anchor=(.5,-.24), ncol=3, frameon=False)
    export(fig, "fig2_verdicts_p2")


def fig_control():
    path = ROOT / "results/master/positive_control_fisher.csv"
    if not path.exists():
        path = ROOT / "submission/results/master/positive_control_fisher.csv"
    ctl = pd.read_csv(path)
    fig, (rates, significance) = plt.subplots(2, 1, figsize=(5.7, 3.6), sharex=True,
        gridspec_kw={"height_ratios": [1.2, 1]}, layout="constrained")
    rates.plot(ctl.s, ctl.observed, "o-", color=BLUE, label="Observed exclusive rate")
    rates.plot(ctl.s, ctl.floor, "s--", color=ORANGE, label="Fisher power floor")
    rates.set_ylabel("Probability")
    rates.legend(loc="upper left", frameon=False, ncol=2, fontsize=9)
    rates.set_ylim(0, 0.45)
    significance.semilogy(ctl.s, ctl.fisher_p, "o-", color=DARK)
    significance.axhline(ALPHA, color=ORANGE, ls="--", lw=1, label="0.05 level")
    significance.set(xlabel="Injected structural fraction s", ylabel="Fisher p-value")
    significance.legend(loc="lower left", frameon=False, fontsize=9)
    fig.canvas.draw()
    assert abs(rates.get_position().width - significance.get_position().width) < 0.001
    export(fig, "fig3_positive_control")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--control-only", action="store_true")
    parser.add_argument("--confirmation-only", action="store_true")
    parser.add_argument("--floors-only", action="store_true")
    parser.add_argument("--verdicts-only", action="store_true")
    parser.add_argument("--out", type=Path, default=OUT)
    args = parser.parse_args()
    OUT = args.out
    OUT.mkdir(parents=True, exist_ok=True)
    if args.control_only:
        fig_control()
        sys.exit(0)
    if args.confirmation_only:
        fig_confirmation()
        sys.exit(0)
    if not args.verdicts_only:
        fig_floors()
    if not args.floors_only:
        fig_verdicts()
    if not (args.floors_only or args.verdicts_only):
        fig_control()
