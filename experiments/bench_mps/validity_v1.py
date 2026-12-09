"""Evaluate BENCH-MPS v1 or its fixed-size v3 replication with the same protocol."""
import argparse
import json
import math
import sys
import subprocess
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import ndtri
from scipy.stats import rankdata

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "experiments"))
from benchmark_adequacy_test import CAL_ROWS, WINDOW, STRIDE, conditional_residual, runs_of, smooth_marginal, var_residual_score
from bat_power import pi_plan, planning_result

DATA = ROOT / "data/bench_mps_v1"
OUT = ROOT / "results/master/bench_mps.csv"
FAMILIES = {"s4": "VAR-res", "cond": "Cond-res", "catch": "CATCH", "gdformer": "GDformer",
            "rank": "Rank-LR"}


def rank_covariances(windows):
    """Gaussian rank correlations, with midranks for ties and a fixed ridge."""
    z = ndtri((rankdata(windows, axis=1) - 0.5) / windows.shape[1])
    z -= z.mean(axis=1, keepdims=True)
    norms = np.linalg.norm(z, axis=1, keepdims=True)
    z /= np.where(norms > 0, norms, 1.)
    cov = z.transpose(0, 2, 1) @ z
    idx = np.arange(cov.shape[-1])
    cov[:, idx, idx] = 1. + 1e-6
    return cov


def rank_lr_score(x, reference_rows, shrinkage=0.):
    ends = np.arange(WINDOW, len(x) + 1, STRIDE) - 1
    windows = np.lib.stride_tricks.sliding_window_view(x, WINDOW, axis=0)[::STRIDE].transpose(0, 2, 1)
    cov = rank_covariances(windows)
    if shrinkage:
        cov = (1 - shrinkage) * cov + shrinkage * np.eye(x.shape[1])
    reference = cov[(ends >= reference_rows.start) & (ends < reference_rows.stop)].mean(axis=0)
    trace = np.einsum("ij,tji->t", np.linalg.inv(reference), cov)
    score = np.full(len(x), np.nan)
    score[ends] = WINDOW * (trace - x.shape[1] + np.linalg.slogdet(reference)[1]
                            - np.linalg.slogdet(cov)[1])
    return score


def write_v3_design(dataset):
    manifest = json.loads((dataset / "manifest.json").read_text())
    v1 = pd.read_csv(OUT).set_index("family").loc["Cond-res"]
    p = round(v1.delta, 3)
    required = math.floor(1.96**2 * p * (1-p) / (p-.05)**2) + 1
    design = dict(series=manifest["n_series"], seed=manifest["seed"], structural=manifest["totals"]["structural"],
                  marginal=manifest["totals"]["marginal"], planning_minimum=int(v1.m_star),
                  assumed_gain=p, target=.05, resolution_minimum=required)
    pd.DataFrame([design]).to_csv(OUT.with_name("bench_mps_v3_design.csv"), index=False)


def main(version="v1"):
    v3 = version == "v3"
    dataset = ROOT / "data" / f"bench_mps_{version}"
    families = {"s4": "v3 VAR-res", "cond": "v3 Cond-res"} if v3 else FAMILIES
    counts = []
    calibration_audit = []
    sources = sorted((dataset / "series").glob("*.npz"))
    expected = 240 if v3 else 120
    if len(sources) != expected:
        raise ValueError(f"Expected {expected} saved {version} series, found {len(sources)}")
    for source in sources:
        with np.load(source) as data:
            x, y, segments, train_end = data["X"], data["label"], data["segments"], int(data["fit_end"])
        cal_end = train_end + CAL_ROWS
        eval_start = cal_end + WINDOW
        calibration = slice(train_end + WINDOW, cal_end)
        assert calibration.stop <= eval_start
        assert not np.any(y[train_end:cal_end])
        margin = smooth_marginal(x.astype(float), train_end)
        marginal = margin > np.nanquantile(margin[calibration], .99)
        benign = [(eval_start+a+WINDOW, eval_start+a+WINDOW+100)
                  for a, b in runs_of(y[eval_start:] == 0, 1) if b-a >= 2*WINDOW+100]
        for folder, family in families.items():
            if v3 and folder == "cond":
                raw = conditional_residual(x.astype(float), train_end)
                missing = ~np.isfinite(margin)
                assert np.isnan(raw[missing]).all() and np.isfinite(raw[~missing]).all()
                exported = np.nan_to_num(raw, nan=0.).astype(np.float16)
                path = dataset / "scores" / folder / f"{source.stem}.npy"
                path.parent.mkdir(parents=True, exist_ok=True)
                if not path.exists():
                    np.save(path, exported)
                stored = np.load(path)
                assert stored.dtype == np.float16 and np.array_equal(stored, exported)
                score = stored.astype(float)
            else:
                score = (var_residual_score(x.astype(float), train_end) if folder == "s4" else
                     rank_lr_score(x, calibration) if folder == "rank" else
                     np.load(DATA / "scores" / folder / f"{source.stem}.npy").astype(float))
            assert score.shape == y.shape
            if folder == "cond":
                # The float16 export replaced missing stride endpoints with zero.
                # The marginal and conditional scorers use the same endpoint grid.
                missing = ~np.isfinite(margin)
                assert np.all(score[missing] == 0)
                assert np.isfinite(score[~missing]).all()
                if v3:
                    unmasked_cutoff = np.quantile(score[calibration], .99)
                score[missing] = np.nan
            cal = slice(calibration.start, cal_end-63) if folder == "catch" else calibration
            endpoints = score[cal][np.isfinite(score[cal])]
            cutoff = np.quantile(endpoints, .99)
            hit = score > cutoff
            if v3 and folder == "cond":
                old_cutoff = np.nanquantile(raw[cal].astype(np.float16).astype(float), .99)
                calibration_audit.append(dict(series=source.stem, start=cal.start, stop=cal.stop,
                                              scored=len(endpoints), placeholders=int(missing[cal].sum()),
                                              masked_cutoff=cutoff, previous_cutoff=old_cutoff,
                                              zero_inclusive_cutoff=unmasked_cutoff))
            segment_hit = []
            structural_hit = []
            exclusive_structural = 0
            for seg in segments:
                a, b = int(seg["start"]), int(seg["end"])
                # Label starts before the larger BAT burn-in, but the score footprint
                # can be kept inside evaluation by using only the eligible tail.
                a = max(a, eval_start)
                assert cal_end <= a < b <= len(y)
                segment_hit.append(hit[a:b].any() and not marginal[a:b].any())
                if seg["kind"] == "struct":
                    structural_hit.append(hit[a:b].any())
                    exclusive_structural += segment_hit[-1]
            benign_hit = [hit[a:b].any() and not marginal[a:b].any() for a, b in benign]
            counts.append((family, source.stem, len(segment_hit), len(benign_hit), sum(segment_hit),
                           sum(benign_hit), len(structural_hit), sum(structural_hit), exclusive_structural))
    files = pd.DataFrame(counts, columns=["family","series","m","n","X","K","structural","hits","exclusive_structural"])
    per_series = "bench_mps_v3_per_series.csv" if v3 else "bench_mps_per_series.csv"
    files.to_csv(OUT.with_name(per_series), index=False)
    rows = []
    rng = np.random.default_rng(20261208)
    for family, group in files.groupby("family", sort=False):
        values = group[["m","n","X","K","structural","hits"]].to_numpy()
        m,n,x,k,structural,hits = values.sum(axis=0)
        bm,bn,bx,bk,_,_ = values[rng.integers(len(values), size=(4000,len(values)))].sum(axis=1).T
        lo,hi = np.percentile(bx/bm-bk/bn, [2.5,97.5])
        verdict = "diagnostic" if family == "GDformer" or k/n > .30 else (
            "supported" if lo > .05 else "excluded" if hi < .05 else "undecided")
        rows.append(dict(family=family,series=len(group),m=m,n=n,X=x,K=k,delta=x/m-k/n,
                         lo=lo,hi=hi,verdict=verdict,structural=structural,hits=hits,
                         exclusive_structural=group.exclusive_structural.sum(),benign_rate=k/n))
    summary = pd.DataFrame(rows)
    conditional = summary.family == families["cond"]
    row = summary[conditional].iloc[0]
    rate = pi_plan(row.K, row.n)
    summary.loc[conditional, "pi_plan"] = rate
    summary.loc[conditional, "m_star"] = planning_result(int(row.m), int(row.n), rate)[0]
    library = ROOT.parent / "OpenOnlineTSAD"
    if library.is_dir():
        revision = subprocess.run(["git","-C",str(library),"rev-parse","HEAD"],capture_output=True,text=True)
        summary["openonlinetsad_commit"] = revision.stdout.strip() or "not a Git repository"
    else:
        summary["openonlinetsad_commit"] = "library absent"
    # Keep both versions when replaying either verifier. Preserve historical
    # decimal representations in the other version's rows.
    previous = OUT.read_text().splitlines(keepends=True) if OUT.exists() else []
    fresh = summary.to_csv(index=False, lineterminator="\n").splitlines(keepends=True)
    v1_rows = [line for line in previous[1:] if not line.startswith("v3 ")] if v3 else fresh[1:]
    v3_rows = fresh[1:] if v3 else [line for line in previous[1:] if line.startswith("v3 ")]
    OUT.write_text("".join(fresh[:1] + v1_rows + v3_rows), encoding="utf-8")
    if v3:
        write_v3_design(dataset)
        pd.DataFrame(calibration_audit).to_csv(OUT.with_name("bench_mps_v3_calibration.csv"), index=False)
    print(summary.to_string(index=False))


if __name__ == "__main__":
    from window_control import main as window_control

    parser = argparse.ArgumentParser()
    parser.add_argument("--version", choices=("v1", "v3"), default="v1")
    version = parser.parse_args().version
    main(version)
    if version == "v1":
        window_control()
