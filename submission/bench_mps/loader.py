"""Loader for BENCH-MPS v1.

    from bench_mps import load, series
    ds = load()                 # manifest + list of series
    for s in ds:                # each series is a dict
        s["X"]          float32 (N, d)
        s["label"]      int8    (N,)   1 inside a labelled segment
        s["segments"]   structured array with start / end / kind
        s["fit_end"]    int    end of the training prefix (calibration split follows it)

The series files themselves are not distributed in git; regenerate them with
    python -m bench_mps.build --out data/bench_mps_v1
which reproduces the published benchmark exactly (seed and every design parameter are recorded in
manifest.json).
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
DEFAULT_DIR = HERE.parent / "data" / "bench_mps_v1"


class Dataset:
    def __init__(self, root: Path):
        self.root = Path(root)
        manifest = self.root / "manifest.json"
        if not manifest.exists():
            raise FileNotFoundError(
                f"{manifest} not found. Regenerate the benchmark with "
                f"`python -m bench_mps.build --out {self.root}`."
            )
        self.manifest = json.loads(manifest.read_text(encoding="utf-8"))
        self.files = sorted((self.root / "series").glob("*.npz"))

    def __len__(self) -> int:
        return len(self.files)

    def __iter__(self):
        for f in self.files:
            z = np.load(f)
            yield {"name": f.stem, "X": z["X"], "label": z["label"],
                   "segments": z["segments"], "fit_end": int(z["fit_end"])}

    def __getitem__(self, i: int) -> dict:
        z = np.load(self.files[i])
        return {"name": self.files[i].stem, "X": z["X"], "label": z["label"],
                "segments": z["segments"], "fit_end": int(z["fit_end"])}

    def score(self, detector: str, i: int) -> np.ndarray:
        """Pre-computed structural scores for one series ('s4', 'cond', 'catch' or 'gdformer')."""
        path = self.root / "scores" / detector / f"{self.files[i].stem}.npy"
        if not path.exists():
            raise FileNotFoundError(path)
        return np.load(path)


def load(root: Path | str | None = None) -> Dataset:
    return Dataset(Path(root) if root else DEFAULT_DIR)


def series(root: Path | str | None = None):
    return iter(load(root))
