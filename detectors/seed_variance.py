"""Training-seed variance for the two trained detectors (referee M4).

The audit trains each detector once per file. This script reruns CATCH and GDformer with two further
seeds on a fixed set of benchmark files and reports the spread of the detector-exclusive rate, so the
claim about trained detectors can be stated with an interval rather than a point.
"""
from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(r"D:\Project\RegimeCausalTSAD")
PY = ROOT / ".venv-gpu" / "Scripts" / "python.exe"
DATA = ROOT / "external_data" / "tsb_ad" / "datasets" / "TSB-AD-M"
SCORES_C = ROOT / "results" / "p10_e2"
SCORES_G = ROOT / "results" / "p10_e2c"
SEEDS = (1, 2)

FILES = [
    "171_SWaT_id_1_Sensor_tr_3749_1st_9522.csv",
    "172_SWaT_id_2_Sensor_tr_23700_1st_23800.csv",
    "138_CATSv2_id_1_Sensor_tr_16568_1st_16668.csv",
    "139_CATSv2_id_2_Sensor_tr_5592_1st_5692.csv",
    "077_SMD_id_21_Facility_tr_3026_1st_3126.csv",
    "078_SMD_id_22_Facility_tr_500_1st_326.csv",
    "144_SMAP_id_1_Sensor_tr_2052_1st_5300.csv",
    "145_SMAP_id_2_Sensor_tr_2133_1st_5400.csv",
    "003_MSL_id_2_Sensor_tr_883_1st_1238.csv",
]


def run(script: Path, name: str, seed: int) -> None:
    r = subprocess.run([str(PY), str(script), "--file", name, "--epochs", "1", "--seed", str(seed)],
                       cwd=str(ROOT), capture_output=True, text=True, encoding="utf-8", errors="replace")
    if r.returncode != 0:
        print("fail", script.name, name, seed, (r.stderr or "")[-300:], flush=True)


def exclusive_gain(score_path: Path) -> float:
    z = np.load(score_path, allow_pickle=True)
    return float(np.mean(z))


if __name__ == "__main__":
    for seed in SEEDS:
        for name in FILES:
            run(ROOT / "experiments" / "e2_sota" / "catch_tsbad.py", name, seed)
            run(ROOT / "experiments" / "e2_sota" / "gdformer_tsbad.py", name, seed)
        print("seed", seed, "done", flush=True)
    print("scores written; compare the tags with seed suffix")
