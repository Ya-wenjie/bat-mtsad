"""Emit the held-out-calibration table and a short summary for the manuscript."""
import pathlib

import pandas as pd

ROOT = pathlib.Path(r"D:\Project\RegimeCausalTSAD")
df = pd.read_csv(ROOT / "results" / "heldout_budget" / "by_dataset.csv")
df = df.sort_values("delta")

lines = [
    r"\begin{table}[t]",
    r"\centering",
    r"\small",
    r"\setlength{\tabcolsep}{3.5pt}",
    r"\caption{Held-out benign calibration. Each detector is thresholded at the 1\% quantile on one half",
    r"of the benign runs and evaluated on the other half, so neither the threshold nor the evaluated",
    r"windows share rows. $r_A$ and $r_M$ are the realised alarm rates of the structural and marginal",
    r"streams on the evaluation half; the budget check requires both at or below $2\%$. $\hat\Delta$ is",
    r"the exclusive gain with a Newcombe interval. Daggers mark cells below 30 segments.}",
    r"\label{tab:heldout}",
    r"\resizebox{\linewidth}{!}{%",
    r"\begin{tabular}{lrrrrrll}",
    r"\toprule",
    r"Benchmark & $m$ & $n$ & $X$ & $K$ & $r_A$ / $r_M$ & $\hat\Delta$ [95\% CI] & Verdict \\",
    r"\midrule",
]
for r in df.itertuples():
    mark = r"$^{\dagger}$" if r.segments < 30 else ""
    ci = f"[{r.ci_lo:+.3f},{r.ci_hi:+.3f}]" if pd.notna(r.ci_lo) else "--"
    lines.append(f"{r.dataset}{mark} & {int(r.segments)} & {int(r.windows)} & {int(r.X)} & {int(r.K)} & "
                 f"{r.A_rate:.3f} / {r.M_rate:.3f} & {r.delta:+.3f} {ci} & {r.verdict} \\\\")
lines += [r"\bottomrule", r"\end{tabular}}", r"\end{table}", ""]
out = ROOT / "manuscripts" / "is" / "sections" / "heldout_table.tex"
out.write_text("\n".join(lines), encoding="utf-8")

passed = int(df.budget_pass.sum())
print("rows", len(df), "passed", passed)
print(df[["dataset", "segments", "delta", "ci_lo", "ci_hi", "verdict", "budget_pass"]].to_string(index=False))
print("closest:", df.loc[df.delta.idxmax(), "dataset"], df.delta.max(), df.ci_lo.max())
