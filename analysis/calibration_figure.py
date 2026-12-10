"""Before/after calibration figure from the cached score streams.

For each reportable comparison, the marginal reference is thresholded twice on the same held-out
evaluation endpoints: once on the frozen calibration block (1% quantile of the scores over the 900 rows
after the training prefix) and once on the calibration half of the benign runs. Bars give the realised
alarm rate on identical endpoints; the dotted and dashed lines mark the nominal 1% and the 2% ceiling.
"""
from __future__ import annotations

import pathlib
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = pathlib.Path(r"D:\Project\RegimeCausalTSAD")
sys.path.insert(0, str(ROOT / "experiments"))
from benchmark_adequacy_test import runs_of  # noqa: E402

CACHE = ROOT / "results" / "heldout_budget" / "scores"
OUT = ROOT / "manuscripts" / "is" / "figures"
WINDOW, STRIDE, MIN_LEN = 128, 8, 30
CAL_ROWS = 900
BLUE, ORANGE, GREY = "#135C89", "#A34513", "#8A8A8A"

plt.rcParams.update({
    "font.family": "Times New Roman", "font.size": 9, "pdf.fonttype": 42,
    "svg.fonttype": "none", "axes.spines.top": False, "axes.spines.right": False,
    "axes.titlesize": 10, "axes.labelsize": 9, "lines.linewidth": 1,
})


def split_runs(runs, total):
    half, cal, ev, acc = total / 2.0, [], [], 0.0
    for a, b in runs:
        L = b - a
        if acc + L <= half:
            cal.append((a, b))
        elif acc >= half:
            ev.append((a, b))
        else:
            cut = int(round(half - acc))
            if cut >= MIN_LEN:
                cal.append((a, a + cut))
            if L - cut >= MIN_LEN:
                ev.append((a + cut, b))
        acc += L
    return cal, ev


def endpoints(runs, train_end):
    idx = [np.arange(a + train_end + WINDOW, b + train_end - WINDOW, STRIDE)
           for a, b in runs if b + train_end - WINDOW > a + train_end + WINDOW]
    return np.concatenate(idx) if idx else np.array([], dtype=int)


rows = []
for f in sorted(CACHE.glob("*.npz")):
    z = np.load(f)
    sM = z["s_M"].astype(np.float64)
    y, train_end = z["label"], int(z["train_end"])
    ben = runs_of(y[train_end:] == 0, MIN_LEN)
    if not ben:
        continue
    total = sum(b - a for a, b in ben)
    cal_runs, ev_runs = split_runs(ben, total)
    if not cal_runs or not ev_runs:
        continue
    cal_idx, ev_idx = endpoints(cal_runs, train_end), endpoints(ev_runs, train_end)
    if len(cal_idx) < 50 or len(ev_idx) < 50:
        continue
    fit = slice(train_end + WINDOW, min(train_end + CAL_ROWS, len(sM)))
    vals = sM[fit][np.isfinite(sM[fit])]
    if not len(vals):
        continue
    t_frozen = float(np.quantile(vals, 0.99))
    t_held = float(np.nanquantile(sM[cal_idx], 0.99))
    ev = np.nan_to_num(sM[ev_idx], nan=-1e9)
    rows.append(dict(dataset=f.stem.split("_")[1],
                     frozen=float(np.mean(ev > t_frozen)),
                     held=float(np.mean(ev > t_held))))

df = pd.DataFrame(rows)
agg = df.groupby("dataset")[["frozen", "held"]].mean()
order = ["SWaT", "Exathlon", "SMAP", "GHL", "LTDB", "SMD", "SVDB", "MITDB", "CATSv2"]
agg = agg.loc[[d for d in order if d in agg.index]].iloc[::-1]

fig, ax = plt.subplots(figsize=(6.45, 2.6), layout="constrained")
y = np.arange(len(agg))
ax.barh(y + 0.19, np.maximum(agg.frozen.values, 2e-4), height=0.36, color=ORANGE, label="frozen calibration block")
ax.barh(y - 0.19, np.maximum(agg.held.values, 2e-4), height=0.36, color=BLUE, label="held-out benign half")
ax.set_yticks(y)
ax.set_yticklabels(agg.index)
ax.set_xscale("log")
ax.set_xlim(2e-4, 1.2)
ax.axvline(0.01, color=GREY, lw=0.8, ls=":")
ax.axvline(0.02, color=GREY, lw=0.8, ls="--")
ax.set_xlabel("realised marginal alarm rate on the same evaluation endpoints")
ax.text(0.0105, len(agg) - 0.45, "1\\%", fontsize=7.5, color=GREY)
ax.text(0.0215, len(agg) - 0.45, "2\\% ceiling", fontsize=7.5, color=GREY)
ax.legend(frameon=False, fontsize=7.5, loc="lower right")
for i, (fr, he) in enumerate(zip(agg.frozen.values, agg.held.values)):
    ax.text(max(fr, 2e-4) * 1.18, i + 0.19, f"{100*fr:.1f}", va="center", fontsize=6.5, color=ORANGE)
    ax.text(max(he, 2e-4) * 1.18, i - 0.19, f"{100*he:.1f}", va="center", fontsize=6.5, color=BLUE)
for ext in ("pdf", "svg", "png"):
    fig.savefig(OUT / f"fig_calibration.{ext}", dpi=600)
plt.close(fig)
print(agg.round(4).to_string())
