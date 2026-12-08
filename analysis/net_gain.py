"""Net structural gain and paired McNemar test from the per-file confusion matrices."""
import pathlib

import numpy as np
import pandas as pd
from scipy.stats import binom

ROOT = pathlib.Path(r"D:\Project\RegimeCausalTSAD")
F = {
    "VAR-res": ROOT / "results" / "p10_bat" / "per_file_s4.csv",
    "Cond-res": ROOT / "results" / "p10_bat" / "per_file_cond.csv",
    "GDN": ROOT / "results" / "p10_bat_gdn" / "per_file.csv",
}

rows = []
for fam, path in F.items():
    if not path.exists():
        continue
    df = pd.read_csv(path)
    seg = "n_segments" if "n_segments" in df.columns else "segments"
    ben = "n_benign_runs" if "n_benign_runs" in df.columns else "benign_runs"
    for ds, g in df.groupby("dataset"):
        m, n = int(g[seg].sum()), int(g[ben].sum())
        b, c = int(g.seg_S_only.sum()), int(g.seg_M_only.sum())
        bb, bc = int(g.ben_S_only.sum()), int(g.ben_M_only.sum())
        if m == 0 or n == 0:
            continue
        d_net = (b - c) / m - (bb - bc) / n
        # McNemar on segments, exact two-sided
        disc = b + c
        p_mcn = float(min(1.0, 2 * binom.sf(min(b, c) - 1, disc, 0.5))) if disc else 1.0
        rows.append({"family": fam, "dataset": ds, "m": m, "n": n,
                     "seg_AmB": b, "seg_BmA": c, "ben_AmB": bb, "ben_BmA": bc,
                     "d_net": round(d_net, 4), "mcnemar_p": p_mcn})

out = pd.DataFrame(rows).sort_values("d_net")
print(out.to_string(index=False))
out.to_csv(ROOT / "results" / "p10_effectsize" / "net_gain.csv", index=False)
rep = out[out.m >= 30]
print("\nreportable: mean d_net =", round(rep.d_net.mean(), 4),
      "| positive:", int((rep.d_net > 0).sum()), "of", len(rep),
      "| McNemar < 0.05:", int((rep.mcnemar_p < 0.05).sum()))
