"""Seed variance of the detector-exclusive rate for the trained detectors."""
from __future__ import annotations

import os
import pathlib

import numpy as np
import pandas as pd
from scipy.stats import beta

ROOT = pathlib.Path(r"D:\Project\RegimeCausalTSAD")
DATA = ROOT / "external_data" / "tsb_ad" / "datasets" / "TSB-AD-M"
WINDOW, MIN_LEN, RATE = 128, 30, 0.01

FILES = [
    ("SWaT", "171_SWaT_id_1_Sensor_tr_3749_1st_9522.csv"),
    ("SWaT", "172_SWaT_id_2_Sensor_tr_23700_1st_23800.csv"),
    ("CATSv2", "138_CATSv2_id_1_Sensor_tr_16568_1st_16668.csv"),
    ("CATSv2", "139_CATSv2_id_2_Sensor_tr_5592_1st_5692.csv"),
    ("SMD", "077_SMD_id_21_Facility_tr_3026_1st_3126.csv"),
    ("SMD", "078_SMD_id_22_Facility_tr_500_1st_326.csv"),
    ("SMAP", "144_SMAP_id_1_Sensor_tr_2052_1st_5300.csv"),
    ("SMAP", "145_SMAP_id_2_Sensor_tr_2133_1st_5400.csv"),
    ("MSL", "003_MSL_id_2_Sensor_tr_883_1st_1238.csv"),
]


def runs_of(mask, min_len=MIN_LEN):
    out, start = [], None
    for i, v in enumerate(mask):
        if v and start is None:
            start = i
        elif not v and start is not None:
            if i - start >= min_len:
                out.append((start, i))
            start = None
    if start is not None and len(mask) - start >= min_len:
        out.append((start, len(mask)))
    return out


def rates(ds, name, seed):
    stem = pathlib.Path(name).stem
    fam = pathlib.Path(name).stem  # unused
    tag = stem[:24] + (f"_s{seed}" if seed else "")
    fam_dir = "p10_e2" if os.environ.get("SEED_FAMILY", "gdformer") == "catch" else "p10_e2c"
    tag = (stem[:28] if fam_dir == "p10_e2" else stem[:24]) + (f"_s{seed}" if seed else "")
    p = ROOT / "results" / fam_dir / f"{tag}_scores.npy"
    if not p.exists():
        return None
    s = np.load(p).astype(np.float64)
    df = pd.read_csv(DATA / name)
    y = df["Label"].to_numpy().astype(int)
    train_end = int(stem.split("_tr_")[1].split("_")[0])
    n = min(len(s), len(y))
    s, y = s[:n], y[:n]
    cal = slice(train_end, min(n, train_end + 900))
    thr = float(np.nanquantile(s[cal], 1 - RATE))
    flag = np.zeros(n, bool)
    flag[train_end:] = np.nan_to_num(s[train_end:], nan=-1e9) > thr
    segs = [(a + train_end, b + train_end) for a, b in runs_of(y[train_end:] == 1)]
    if not segs:
        return None
    med = int(np.median([b - a for a, b in segs]))
    ben = []
    for a, b in runs_of(y[train_end:] == 0):
        a2, b2 = a + train_end + WINDOW, b + train_end - WINDOW
        if b2 - a2 >= med:
            ben.append((a2, min(a2 + med, b2)))
    det = sum(1 for a, b in segs if flag[a:b].any())
    return {"dataset": ds, "file": name, "seed": seed, "segments": len(segs),
            "detected": det, "rate": det / len(segs)}


import os
FAMILY = os.environ.get("SEED_FAMILY", "gdformer")
rows = []
for ds, name in FILES:
    for seed in (0, 1, 2):
        r = rates(ds, name, seed if FAMILY == "gdformer" else seed)
        if r:
            r["family"] = FAMILY
            rows.append(r)
df = pd.DataFrame(rows)
out = ROOT / "results" / "p10_seedvar"
out.mkdir(parents=True, exist_ok=True)
df.to_csv(out / "per_file.csv", index=False)
if len(df):
    piv = df.pivot_table(index=["dataset", "file"], columns="seed", values="rate")
    print(piv.round(3).to_string())
    spread = (piv.max(axis=1) - piv.min(axis=1))
    print("\nmean within-file spread across seeds:", round(float(spread.mean()), 3),
          "| max:", round(float(spread.max()), 3))
    agg = df.groupby("dataset")["rate"].agg(["mean", "std", "count"])
    print("\nby dataset:\n", agg.round(3).to_string())
