"""E2c: run GDformer (2025, official code) on a TSB-AD file.

GDformer's own CLI is used unmodified: we only build the three CSVs it expects (train.csv / test.csv /
test_label.csv, first column treated as an index), run its main_OT.py in train and test mode, and read
the per-point scores it writes to results/<dataset>.csv (columns ground_truth, pred, test_criterion).

Usage (GPU venv):
  .venv-gpu\\Scripts\\python.exe experiments\\e2_sota\\gdformer_tsbad.py --file <TSB-AD csv> --epochs 3
"""
from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(r"D:\Project\RegimeCausalTSAD")
GDF = ROOT / "experiments" / "e2_sota" / "vendor" / "GDformer-main"
DATA = ROOT / "external_data" / "tsb_ad" / "datasets" / "TSB-AD-M"
OUT = ROOT / "results" / "p10_e2c"
WORK = OUT / "gdformer_data"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--file", required=True)
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--win-size", type=int, default=100)
    ap.add_argument("--d-model", type=int, default=256)
    ap.add_argument("--batch-size", type=int, default=64)
ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    path = DATA / args.file
    df = pd.read_csv(path)
    y = df.pop("Label").to_numpy().astype(int)
    X = np.nan_to_num(df.to_numpy(np.float64), nan=0.0)
    train_end = int(path.stem.split("_tr_")[1].split("_")[0])
    tag = path.stem[:24] + (f"_s{args.seed}" if args.seed else "")

    ddir = WORK / tag
    ddir.mkdir(parents=True, exist_ok=True)
    # SMDSegLoader reads three npy files; the scaler is fitted on the train split only.
    np.save(ddir / "SMD_train.npy", X[:train_end].astype(np.float32))
    np.save(ddir / "SMD_test.npy", X[train_end:].astype(np.float32))
    np.save(ddir / "SMD_test_label.npy", y[train_end:].astype(np.int64).reshape(-1, 1))

    d = X.shape[1]
    # The loader dispatches on a hard-coded dataset name (SMD/MSL/SMAP/PSM/SWaT/NIPS) and uses the same
    # three CSVs for all of them, so we pick the matching one as the loader key and keep our own tag only
    # in the data directory and the saved artefacts.
    loader_key = "SMD"   # the generic CSV loader: train.csv / test.csv / test_label.csv
    res_dir = OUT / "gdformer_results"
    res_dir.mkdir(parents=True, exist_ok=True)
    common = [sys.executable, "main_OT.py",
              "--dataset", loader_key, "--data_path", str(ddir),
              "--input_c", str(d), "--output_c", str(d),
              "--win_size", str(args.win_size), "--d_model", str(args.d_model),
              "--batch_size", str(args.batch_size), "--num_epochs", str(args.epochs),
              "--model_save_path", str(OUT / "gdformer_ckpt"),
              "--results", str(res_dir)]
    t0 = time.time()
    for mode in ("train", "test"):
        r = subprocess.run(common + ["--mode", mode], cwd=str(GDF), capture_output=True,
                           text=True, encoding="utf-8", errors="replace")
        print(f"[{mode}] rc={r.returncode} elapsed={time.time()-t0:.0f}s", flush=True)
        if r.returncode != 0:
            print((r.stdout or "")[-1200:])
            print((r.stderr or "")[-1500:])
            return 1

    res = pd.read_csv(res_dir / f"{loader_key}.csv")
    scores = res["test_criterion"].to_numpy(np.float64)
    labels = res["ground_truth"].to_numpy(int)

    OUT.mkdir(parents=True, exist_ok=True)
    np.save(OUT / f"{tag}_scores.npy", scores)
    np.save(OUT / f"{tag}_labels.npy", labels)
    (OUT / f"{tag}_meta.json").write_text(json.dumps({
        "file": path.name, "model": "GDformer (official code, 2025)",
        "train_end": train_end, "n": len(X), "dim": d, "win_size": args.win_size,
        "d_model": args.d_model, "epochs": args.epochs,
        "n_scored": int(len(scores)), "elapsed_seconds": time.time() - t0,
        "score_source": "vendor results/<dataset>.csv column test_criterion"}, indent=2),
        encoding="utf-8")
    print(f"saved {tag}: scored={len(scores)} d={d} elapsed={time.time()-t0:.0f}s")
    shutil.rmtree(ddir, ignore_errors=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
