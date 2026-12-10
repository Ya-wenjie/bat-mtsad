"""Cache the two residual-family score streams per benchmark file, one .npz per file.

Scoring is the expensive part; caching makes the held-out-benign analysis resumable and lets the
calibration protocol be re-run without recomputing.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(r"D:\Project\RegimeCausalTSAD")
sys.path.insert(0, str(ROOT / "experiments"))
import structural_statistics_suite as suite  # noqa: E402
from benchmark_adequacy_test import smooth_marginal  # noqa: E402

DATA = ROOT / "external_data" / "tsb_ad" / "datasets" / "TSB-AD-M"
CACHE = ROOT / "results" / "heldout_budget" / "scores"
WINDOW, STRIDE = 128, 8


def main() -> int:
    CACHE.mkdir(parents=True, exist_ok=True)
    files = sorted(DATA.glob("*.csv"))
    done = skipped = 0
    for i, f in enumerate(files, 1):
        out = CACHE / f"{f.stem}.npz"
        if out.exists():
            skipped += 1
            continue
        df = pd.read_csv(f)
        y = df.pop("Label").to_numpy().astype(int)
        X = np.nan_to_num(df.to_numpy(np.float64), nan=0.0)
        train_end = int(f.stem.split("_tr_")[1].split("_")[0])
        if train_end < 3 * WINDOW or train_end >= len(X) - WINDOW:
            continue
        s_S = suite.suite_scores(X, train_end, WINDOW, STRIDE)["S4_varresid"]
        s_M = smooth_marginal(X, train_end)
        np.savez_compressed(out, s_S=s_S.astype(np.float32), s_M=s_M.astype(np.float32),
                            label=y, train_end=train_end)
        done += 1
        print(f"{i}/{len(files)} {f.name[:44]} rows={len(X)} done={done} skipped={skipped}", flush=True)
    print("finished", done, "new,", skipped, "cached", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
