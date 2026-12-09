"""Known-parameter BENCH-MPS v2 oracle, replaying the archived generator seed."""
import argparse
import json
from pathlib import Path

import numpy as np

from build_bench_mps_v2 import build_series

ROOT = Path(__file__).resolve().parents[2]
SEED, N_SERIES, WINDOW, CAL_ROWS, RATE = 20261208, 120, 128, 900, 0.01
COMMIT = "4c8714d1871c88bca12fd377a065416ee9823730"


def score(x, a, sigma0, sigma1):
    z = np.vstack((x[:1], x[1:] - x[:-1] @ a.T))
    inverse_diff = np.linalg.inv(sigma0) - np.linalg.inv(sigma1)
    logdet_diff = np.linalg.slogdet(sigma0)[1] - np.linalg.slogdet(sigma1)[1]
    daily = 0.5 * (np.einsum("ti,ij,tj->t", z, inverse_diff, z) + logdet_diff)
    cumulative = np.r_[0.0, daily.cumsum()]
    return np.r_[np.full(WINDOW - 1, np.nan), cumulative[WINDOW:] - cumulative[:-WINDOW]]


def measure(x, segments, fit_end, a, sigma0, sigma1):
    scores = score(x, a, sigma0, sigma1)
    cal_end = fit_end + CAL_ROWS
    calibration = scores[fit_end + WINDOW - 1:cal_end]
    threshold = float(np.quantile(calibration, 1 - RATE))
    alarms = scores > threshold
    structural = [(int(s["start"]), int(s["end"])) for s in segments if s["kind"] == "struct"]
    hits = [start for start, end in structural if alarms[start:end].any()]
    benign = []
    benign_points = []
    # Start after calibration and guard both sides of each test benign run.
    start = cal_end
    for end, next_start in [(int(s["start"]), int(s["end"])) for s in segments] + [(len(x), len(x))]:
        lo, hi = start + WINDOW, end - WINDOW
        if hi > lo:
            benign_points.extend(alarms[lo:hi])
        if hi - lo >= 100:
            benign.append(bool(alarms[lo:lo + 100].any()))
        start = next_start
    return dict(detected=len(hits), structural=len(structural), hit_starts=hits,
                benign_alarms=sum(benign), benign_windows=len(benign),
                benign_point_alarms=int(np.sum(benign_points)), benign_points=len(benign_points),
                calibration_alarms=int((calibration > threshold).sum()), calibration_points=len(calibration))


def replay():
    rng = np.random.default_rng(SEED)
    for i in range(N_SERIES):
        yield i, build_series(rng)


def summarize(rows):
    counts = {key: sum(row[key] for row in rows) for key in (
        "detected", "structural", "benign_alarms", "benign_windows", "benign_point_alarms",
        "benign_points", "calibration_alarms", "calibration_points")}
    return dict(series=len(rows), **counts, structural_recall=counts["detected"] / counts["structural"],
                benign_rate=counts["benign_alarms"] / counts["benign_windows"],
                benign_point_rate=counts["benign_point_alarms"] / counts["benign_points"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "results/p10_v2_oracle/known_parameters.json")
    args = parser.parse_args()
    rows = []
    for i, (x, label, segments, fit_end, a, sigma0, sigma1) in replay():
        with np.load(ROOT / f"data/bench_mps_v2/series/series_{i:04d}.npz") as archived:
            np.testing.assert_array_equal(x.astype(np.float32), archived["X"])
            np.testing.assert_array_equal(label, archived["label"])
            np.testing.assert_array_equal(segments, archived["segments"])
            assert fit_end == archived["fit_end"]
        rows.append(dict(series=i, **measure(x, segments, fit_end, a, sigma0, sigma1)))
    output = dict(seed=SEED, openonlinetsad_commit=COMMIT, window=WINDOW,
                  summary=summarize(rows), per_series=rows)
    args.output.write_text(json.dumps(output, indent=2) + "\n", encoding="utf-8")
    print(output["summary"])


if __name__ == "__main__":
    main()
