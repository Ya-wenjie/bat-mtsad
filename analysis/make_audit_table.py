"""Emit the audit appendix under the effect-size rule, with the delta_min sensitivity."""
import pathlib

import pandas as pd

ROOT = pathlib.Path(r"D:\Project\RegimeCausalTSAD")
OUT = ROOT / "manuscripts" / "is" / "sections" / "audit_table.tex"

df = pd.read_csv(ROOT / "results" / "p10_effectsize" / "effectsize_cells.csv")


def verdict(lo, hi, dmin):
    if pd.isna(lo):
        return "undecided"
    if lo > dmin:
        return "supported"
    if hi < dmin:
        return "excluded"
    return "undecided"


for d, col in ((0.02, "v02"), (0.05, "v05"), (0.10, "v10")):
    df[col] = [verdict(l, h, d) for l, h in zip(df.ci_lo, df.ci_hi)]

df = df.sort_values(["delta", "family"]).reset_index(drop=True)
lines = [
    r"\begin{table}[t]",
    r"\centering",
    r"\scriptsize",
    r"\setlength{\tabcolsep}{3pt}",
    r"\caption{Full audit. Every benchmark$\times$detector cell with its segment count $m$, benign",
    r"comparison windows $n$, detector-exclusive counts $X$ and $K$, the estimated structural gain",
    r"$\hat\Delta=\hat p-\hat\pi$, its Newcombe 95\% interval, and the verdict under",
    r"$\delta_{\min}=0.05$ together with the sensitivity at $0.02$ and $0.10$. Cells with $m<30$ are",
    r"marked and are not counted as evidence in the main text.}",
    r"\label{tab:audit}",
    r"\resizebox{\linewidth}{!}{%",
    r"\begin{tabular}{llrrrrrrlll}",
    r"\toprule",
    r"Detector & Benchmark & $m$ & $n$ & $X$ & $K$ & $\hat\Delta$ & 95\% CI &"
    r" $\delta{=}.05$ & $\delta{=}.02$ & $\delta{=}.10$ \\",
    r"\midrule",
]
for _, r in df.iterrows():
    mark = r"$^{\dagger}$" if r.m < 30 else ""
    ci = (f"[{r.ci_lo:+.3f}, {r.ci_hi:+.3f}]" if pd.notna(r.ci_lo) else "--")
    lines.append(
        f"{r.family} & {r.dataset}{mark} & {int(r.m)} & {int(r.n)} & {int(r.X)} & {int(r.K)} & "
        f"{r.delta:+.3f} & {ci} & {r.v05} & {r.v02} & {r.v10} \\\\")
lines += [r"\bottomrule", r"\end{tabular}}", r"\end{table}", ""]
OUT.write_text("\n".join(lines), encoding="utf-8")
print("wrote", OUT)
for c in ("v02", "v05", "v10"):
    print(c, df[df.m >= 30][c].value_counts().to_dict())
