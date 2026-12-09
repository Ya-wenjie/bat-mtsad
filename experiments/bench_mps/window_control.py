"""Calibration-only choice and held-out evaluation of the BENCH-MPS window control."""
import csv
import subprocess

import numpy as np
import pandas as pd

from validity_v1 import (CAL_ROWS, DATA, OUT, ROOT, WINDOW, rank_lr_score,
                         runs_of, smooth_marginal)

LENGTH = 100
FAMILY = "Window Rank-LR"
AUDIT = OUT.with_name("bench_mps_window_calibration.csv")


def score_pair(x, fit_end, ref_end, shrink):
    reference = slice(0, fit_end) if shrink else slice(fit_end + WINDOW, ref_end)
    joint = rank_lr_score(x, reference, shrinkage=.1 if shrink else 0.)
    return smooth_marginal(x.astype(float), fit_end), joint


def maxima(scores, start, end):
    # All eligible starts, weighted equally. Overlaps are for choosing cutoffs only.
    return np.column_stack([
        np.nanmax(np.lib.stride_tricks.sliding_window_view(s[start+WINDOW:end-WINDOW], LENGTH),
                  axis=1) for s in scores])


def cutoffs(pool):
    marginal, joint = pool.T
    allowed = len(pool) // 100
    # With a strict comparison, ties at the cutoff are conservatively excluded.
    mt = np.sort(marginal)[-allowed-1]
    jt = np.sort(np.where(marginal <= mt, joint, -np.inf))[-allowed-1]
    return mt, jt


def calibration(sources, pilot, shrink):
    pools, checks = [], []
    for path in sources:
        with np.load(path) as d:
            fit = int(d["fit_end"])
            end = fit + CAL_ROWS
            assert not d["label"][fit:end].any()
            split = fit + CAL_ROWS // 2 if pilot else end
            scores = score_pair(d["X"][:end], fit, split, shrink)
        pools.append(maxima(scores, fit, split))
        if pilot:
            checks.append(maxima(scores, split, end))
    pool = np.concatenate(pools)
    thresholds = cutoffs(pool)
    rows = []
    for phase, sample in [("fit", pool)] + ([("check", np.concatenate(checks))] if pilot else []):
        margin, joint = (sample > thresholds).T
        rows.append(dict(stage="pilot" if pilot else "final", phase=phase, shrink=shrink,
                         marginal_cut=thresholds[0], joint_cut=thresholds[1], n=len(sample),
                         marginal_hits=margin.sum(), exclusive_hits=(joint & ~margin).sum()))
    return thresholds, rows


def evaluate(sources, thresholds, shrink):
    records = []
    for path in sources:
        with np.load(path) as d:
            fit = int(d["fit_end"])
            end = fit + CAL_ROWS
            start = end + WINDOW
            margin, joint = [s > t for s, t in zip(score_pair(d["X"], fit, end, shrink), thresholds)]
            segments = d["segments"]
            benign = [(start+a+WINDOW, start+a+WINDOW+LENGTH)
                      for a,b in runs_of(d["label"][start:] == 0, 1) if b-a >= 2*WINDOW+LENGTH]
            def hits(a, b):
                return joint[a:b].any(), margin[a:b].any()
            j,m = np.array([hits(max(start, s["start"]), s["end"]) for s in segments]).T
            bj,bm = np.array([hits(a,b) for a,b in benign]).T
            struct = segments["kind"] == "struct"
            records.append(dict(family=FAMILY,series=path.stem,m=len(j),n=len(bj),
                                X=(j & ~m).sum(),K=(bj & ~bm).sum(),structural=struct.sum(),
                                hits=j[struct].sum(),exclusive_structural=(j & ~m & struct).sum(),
                                benign_marginal=bm.sum(),benign_joint=bj.sum()))
    return pd.DataFrame(records)


def update_rows(path, records):
    # Keep archived rows byte-for-byte. This script owns only the new family.
    with path.open(encoding="utf-8") as f:
        lines = f.readlines()
    fields = next(csv.reader(lines))
    with path.open("w", newline="", encoding="utf-8") as f:
        f.writelines(line for line in lines if not line.startswith(FAMILY + ","))
        csv.DictWriter(f, fields, lineterminator="\n").writerows(records[fields].to_dict("records"))


def main():
    sources = sorted((DATA/"series").glob("*.npz"))
    assert len(sources) == 120
    _, audit = calibration(sources, pilot=True, shrink=False)
    shrink = audit[-1]["exclusive_hits"] / audit[-1]["n"] > .05
    if shrink:
        _, fallback = calibration(sources, pilot=True, shrink=True)
        audit.extend(fallback)
    thresholds, final = calibration(sources, pilot=False, shrink=shrink)
    pd.DataFrame(audit + final).to_csv(AUDIT, index=False)
    files = evaluate(sources, thresholds, shrink)
    m,n,x,k = files[["m","n","X","K"]].sum()
    rng = np.random.default_rng(20261208)
    mb,nb,xb,kb = files[["m","n","X","K"]].to_numpy()[
        rng.integers(len(files), size=(4000,len(files)))].sum(axis=1).T
    lo,hi = np.percentile(xb/mb-kb/nb, [2.5,97.5])
    verdict = ("diagnostic" if k/n > .05 else "supported" if lo > .05 else
               "excluded" if hi < .05 else "undecided")
    lib = ROOT.parent / "OpenOnlineTSAD"
    revision = (subprocess.check_output(["git","-C",str(lib),"rev-parse","HEAD"],text=True).strip()
                if (lib/".git").exists() else "not a Git repository" if lib.exists() else "library absent")
    summary = dict(family=FAMILY, series=len(files), m=m,n=n,X=x,K=k,delta=x/m-k/n,
                   lo=lo,hi=hi,verdict=verdict,benign_rate=k/n,pi_plan="",m_star="",
                   openonlinetsad_commit=revision)
    summary.update(files[["structural","hits","exclusive_structural"]].sum().to_dict())
    files.to_csv(OUT.with_name("bench_mps_window_per_series.csv"), index=False)
    update_rows(OUT.with_name("bench_mps_per_series.csv"), files)
    update_rows(OUT, pd.DataFrame([summary]))
    print(summary)


if __name__ == "__main__":
    main()
