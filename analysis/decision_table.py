"""Table C.15: frozen verdict, strict budget screen, and held-out recalibration for the same comparison."""
import pathlib

import pandas as pd

ROOT = pathlib.Path(r"D:\Project\RegimeCausalTSAD")
master = pd.read_csv(ROOT / "results" / "master" / "cells.csv")
fb = pd.read_csv(ROOT / "results" / "heldout_budget" / "file_bootstrap.csv")
pr = pd.read_csv(ROOT / "results" / "heldout_budget" / "pooled_rates.csv").set_index("dataset")
frozen = master[(master.family == "VAR-res") & (master.m >= 30)].set_index("dataset")

lines = [
    r"\begin{table}[H]", r"\centering", r"\footnotesize", r"\setlength{\tabcolsep}{2.5pt}",
    r"\caption{Three readings of the same comparison. \emph{Frozen} is the original verdict on the frozen",
    r"thresholds. \emph{Strict} applies the two-sided point-budget screen to those thresholds; no cell",
    r"passes, twelve because the marginal reference exceeds the ceiling and two because the structural",
    r"stream has no whole-evaluation rate. \emph{Held-out} thresholds each detector on one half of the",
    r"benign runs and counts on the other, and the verdict uses the file-level interval of",
    r"Table~\ref{tab:heldout}. That column is the reading this paper adopts. Only the VAR-residual family",
    r"has archived per-endpoint scores, so the conditional-residual and CATCH cells keep their frozen",
    r"verdicts. The last row is recalibrated but was not admitted in the frozen audit.}",
    r"\label{tab:decision}",
    r"\resizebox{\linewidth}{!}{%",
    r"\begin{tabular}{lclrrr}",
    r"\toprule",
    r"Benchmark & Frozen & Strict budget & $r_A$ / $r_M$ & $\hat\Delta$ [file CI] & Held-out \\",
    r"\midrule",
]
for r in fb.sort_values("delta").itertuples():
    in_frozen = r.dataset in frozen.index
    fv = frozen.loc[r.dataset, "verdict"] if in_frozen else "--"
    star = "" if in_frozen else r"$^{\S}$"
    p = pr.loc[r.dataset]
    lines.append(
        f"{r.dataset}{star} & {fv} & not verified & ${p.A_rate:.4f}$ / ${p.M_rate:.4f}$ & "
        f"${r.delta:+.3f}$ $[{r.ci_lo:+.3f},{r.ci_hi:+.3f}]$ & {r.verdict} \\\\")
lines += [r"\bottomrule", r"\end{tabular}}", r"\end{table}", ""]
(ROOT / "manuscripts" / "is" / "sections" / "decision_table.tex").write_text("\n".join(lines), encoding="utf-8")
print("written")
