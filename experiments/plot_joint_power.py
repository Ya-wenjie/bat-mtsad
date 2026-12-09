"""Plot joint Fisher power for pi=.10 and five points of gain."""
from pathlib import Path

import argparse

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from bat_power import DELTA_MIN, POWER, fisher_power, power_bounds

ROOT = Path(__file__).resolve().parents[1]
FIGURES = ROOT / "manuscripts/is/figures"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=FIGURES)
    parser.add_argument("--from-archive", action="store_true", help="Render the released surface without changing its CSVs")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    cells = pd.read_csv(ROOT / "results/master/cells.csv").query("reportable")
    pi = 0.10
    p = pi + DELTA_MIN
    if args.from_archive:
        source = ROOT / "results/master/joint_power_surface.csv"
        if not source.exists():
            source = ROOT / "submission/results/master/joint_power_surface.csv"
        surface = pd.read_csv(source, index_col="n")
        m_grid = surface.columns.to_numpy(int)
        n_grid = surface.index.to_numpy(int)
        values = surface.to_numpy()
    else:
        m_grid = np.unique(np.r_[np.geomspace(24, 3000, 29).round().astype(int), cells.m])
        n_grid = np.unique(np.r_[np.geomspace(20, 2300, 29).round().astype(int), cells.n])
        values = [[fisher_power(m, n, pi, p) for m in m_grid] for n in n_grid]
    max_n = max(n for n in range(1, max(n_grid)) if power_bounds(n, pi, p)[1] < POWER)
    assert all(power_bounds(n, pi, p)[1] < POWER for n in range(1, max_n + 1))

    plt.rcParams.update({"font.family": "Times New Roman", "font.size": 10.5,
                         "pdf.fonttype": 42, "svg.fonttype": "none"})
    fig, ax = plt.subplots(figsize=(6.1, 3.45), layout="constrained")
    ax.set(xscale="log", yscale="log", xlim=(24, 3000), ylim=(20, 2300),
           xlabel="Labelled segments m", ylabel="Benign windows n")
    ax.axhspan(20, max_n, color="#D3E9F5", alpha=.8, label="80% unattainable at any m")
    contour = ax.contour(m_grid, n_grid, values, levels=[.5, .8, .9],
                         colors=["#0A76C2", "#001B5C", "#C25205"], linewidths=[1.05, 1.5, 1.05])
    ax.clabel(contour, fmt=lambda x: f"{x:.0%}", inline=True)
    points = cells.groupby(["m", "n"], as_index=False).size()
    ax.scatter(points.m, points.n, s=19 + 13 * points["size"], facecolors="#FFFFFF",
               edgecolors="#001B5C", linewidths=1, zorder=4, label="Observed cells")
    for r in cells[cells.adequate].itertuples():
        ax.annotate(r.dataset, (r.m, r.n), xytext=(-8, -3), textcoords="offset points",
                    ha="right", va="center")
    ax.legend(loc="upper left", frameon=False, fontsize=9)
    for ext in ("pdf", "svg", "png"):
        fig.savefig(args.out / f"fig_joint_power.{ext}", dpi=600)
    if not args.from_archive:
        pd.DataFrame(values, index=n_grid, columns=m_grid).rename_axis("n").to_csv(
            ROOT / "results/master/joint_power_surface.csv")
        cells[["family", "dataset", "m", "n"]].to_csv(ROOT / "results/master/joint_power_points.csv", index=False)
    print(f"80% unattainable through n={max_n}; observed at or below: {(cells.n <= max_n).sum()}/{len(cells)}")


if __name__ == "__main__":
    main()
