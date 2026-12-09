"""Post-hoc endpoint audit. Keep native thresholds and window definitions fixed."""
import json
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd

from benchmark_adequacy_test import audit_windows, smooth_marginal

ROOT = Path(__file__).resolve().parents[1]
MASTER = ROOT / "results/master"
DATA = ROOT / "external_data/tsb_ad/datasets/TSB-AD-M"
OUT = ROOT / "manuscripts/is/figures/source"
OUT.mkdir(parents=True, exist_ok=True)
SCORES = ROOT / "results/p10_e2"
FILES = {"CATCH": "bat_catch_per_file.csv", "VAR-res": "per_file_s4.csv",
         "Cond-res": "per_file_cond.csv"}


@lru_cache(None)
def labels(name):
    return pd.read_csv(DATA / name, usecols=["Label"]).Label.to_numpy(dtype=np.int8)


def catch_files():
    for path in SCORES.glob("*_meta.json"):
        if any(s in path.name for s in ("_s1_", "_s2_", "_indiv_")):
            continue
        meta = json.loads(path.read_text())
        yield meta["file"], path.with_name(path.name.replace("_meta.json", "_scores.npy"))


def audit():
    archives = dict(catch_files())
    cells = pd.read_csv(MASTER / "cells.csv").query("reportable")
    rows = []
    for cell in cells.itertuples():
        group = pd.read_csv(MASTER / "per_file" / FILES[cell.family]).query("dataset == @cell.dataset")
        total = {}
        def add(key, value):
            total[key] = total.get(key, 0) + int(value)
        for file in group.itertuples():
            y = labels(file.file)
            ix = np.arange(len(y))
            train = file.calibration_end - 900
            marginal = (ix >= 127) & (ix % 8 == 7) & (ix < len(y)-1)
            a = marginal if cell.family == "Cond-res" else (ix >= 128) & (ix % 8 == 0)
            if cell.family == "CATCH":
                score = np.load(archives[file.file])
                assert len(score) == len(y)
                a = np.isfinite(score)
                x = np.nan_to_num(pd.read_csv(DATA / file.file).drop(columns="Label").to_numpy(float))
                ref = smooth_marginal(x, train)
                np.testing.assert_array_equal(marginal, np.isfinite(ref))
                cal = slice(train + 128, file.calibration_end - 63)
                cut, mcut = [np.nanquantile(v[cal], .99) for v in (score, ref)]
                af, mf = score > cut, ref > mcut
                mask = (ix >= file.evaluation_start) & (y == 0) & marginal & a
                for key, val in [("point_A", af[mask].sum()), ("point_M", mf[mask].sum()), ("point_N", mask.sum())]:
                    add(key, val)
            windows = audit_windows(y, file.evaluation_start)
            for prefix, spans in zip(("seg", "ben"), windows):
                assert len(spans) == getattr(file, "segments" if prefix=="seg" else "benign_runs")
                for lo, hi in spans:
                    common = a[lo:hi] & marginal[lo:hi]
                    add(prefix+"_eligible", common.any())
                    for key, val in [("A", a[lo:hi]), ("M", marginal[lo:hi]), ("common", common)]:
                        add(prefix+"_"+key, val.sum())
                if cell.family == "CATCH":
                    native = sum(af[l:r].any() and not mf[l:r].any() for l,r in spans)
                    assert native == getattr(file, prefix+"_S_only")
                    add(prefix+"_x", sum((af[l:r] & marginal[l:r]).any() and not (mf[l:r] & a[l:r]).any() for l,r in spans))
            if cell.family == "CATCH" and file.file.startswith("171_"):
                np.savez_compressed(OUT/"bat_temporal.npz", channel=x[:,0], score=score,
                    field=pd.read_csv(DATA/file.file,nrows=0).columns[0], cut=cut, train=train,
                    seg=windows[0], ben=windows[1], filename=file.file)
        rows.append(dict(family=cell.family,dataset=cell.dataset,files=cell.contributing_files,
            verdict=cell.verdict,m=cell.m,n=cell.n,X=cell.X,K=cell.K,adjusted=(cell.X-cell.M_only)/cell.m-(cell.K-cell.ben_M_only)/cell.n,
            native_gain=cell.delta,**total))
    pd.DataFrame(rows).to_csv(OUT/"endpoint_audit.csv",index=False)


if __name__ == "__main__":
    audit()



