"""Regenerate all manuscript tables and numerical summaries from their evidence sources."""
from pathlib import Path

import pandas as pd

from bat_power import DELTA_MIN, detection_floor

ROOT = Path(__file__).resolve().parents[1]
SECTIONS = ROOT / "generated_tables"
MASTER = ROOT / "results/master"


def write(name, content):
    (SECTIONS / f"{name}.tex").write_text(content + "\n", encoding="utf-8")


def number(value, fmt=".3f"):
    return "--" if pd.isna(value) else format(value, fmt)


def interval(row):
    if row.interval_method == "degenerate":
        return "degenerate"
    if pd.isna(row.ci_lo):
        return "--"
    return f"[{row.ci_lo:+.3f},{row.ci_hi:+.3f}]"


def table(name, label, caption, headers, rows, columns, *, resize=False, fragment=False):
    lines = [r"\begin{tabular}{" + columns + "}", r"\toprule",
             " & ".join(headers) + r" \\", r"\midrule"]
    lines.extend(" & ".join(map(str, row)) + r" \\" for row in rows)
    lines.extend([r"\bottomrule", r"\end{tabular}"])
    body = "\n".join(lines)
    if not fragment:
        if resize:
            body = r"\resizebox{\linewidth}{!}{%" + "\n" + body + "}"
        body = "\n".join([r"\begin{table}[htbp]", r"\centering\small",
                          r"\setlength{\tabcolsep}{3pt}", rf"\caption{{{caption}}}",
                          rf"\label{{tab:{label}}}", body, r"\end{table}"])
    write(name, body)


def window_table():
    specs = pd.read_csv(MASTER/"window_specs.csv")
    table("window_table","window","Structural scoring windows and the guard on each side of a benign run. "
          "VAR windows count innovations, each of which uses the preceding raw observation.",
          ["Detector","Construction","Window (rows)","Guard (rows)"],
          list(specs.itertuples(index=False, name=None)),"llrr")


def public_tables(cells):
    admitted = cells[cells.reportable]
    audits = []
    for r in cells.itertuples():
        reason = str(r.admission_reason).replace("m<30", "$m<30$").replace("K/n>0.30", "$K/n>0.30$")
        reason = reason.replace("GDN budget failure", "budget").replace("test-based checkpoint", "checkpoint")
        audits.append((r.family, r.dataset, f"{r.contributing_files}/{r.files}", r.m, r.n, r.X, r.K, number(r.delta,"+.3f"),
                       number(r.p_holm,".2g"), "Yes" if r.reportable else "No: "+reason))
    table("audit_table", "audit", r"Admission audit. $X$ and $K$ count detector-exclusive hits. "
          r"File counts show contributing/audited files. Holm values adjust Fisher tests across admitted cells. "
          r"Calibration denotes an unusable split, budget a severe point-budget failure, and checkpoint evaluation-based model selection.",
          ["Detector","Benchmark","Files","$m$","$n$","$X$","$K$",r"$\hat\Delta$","Holm","Admitted"],
          audits, "llrrrrrrrl", resize=True)
    table("main_effects", "main", r"Primary gain estimates and 95\% file-bootstrap intervals.",
          ["Detector","Benchmark","Files",r"$\hat\Delta$","File bootstrap CI","Claim verdict"],
          [(r.family,r.dataset,r.files,number(r.delta,"+.3f"),interval(r),r.verdict)
           for r in admitted.itertuples()], "llrrrl")
    table("adequacy_table", "adequate", r"Planning power at each admitted cell's $\pi_{\rm plan}$. "
          r"The power bound is shown when it certifies unattainability at fixed $n$.",
          ["Detector","Benchmark","$m$","$n$",r"$\pi_{\rm plan}$","First $m$","Bound","Power"],
          [(r.family,r.dataset,r.m,r.n,number(r.pi_plan),
            int(r.m_star) if pd.notna(r.m_star) else r.planning_status.capitalize(),
            number(r.power_upper_bound) if r.planning_status=="unattainable" else "--",
            number(r.power_at_m)) for r in admitted.itertuples()], "llrrrrrr")
    table("netgain_table", "netgain", "", ["Detector","Benchmark","Exclusive hits", "Segment net",
          "Adjusted net","McNemar $p$"],
          [(r.family,r.dataset,f"{r.S_only} / {r.M_only}",number(r.d_net,"+.3f"),
            number(r.d_net_adjusted,"+.3f"),number(r.mcnemar_p,".2g"))
           for r in admitted.itertuples()], "llrrrr", fragment=True)
    floors = admitted[admitted.family=="VAR-res"][["dataset","m","n","pi_plan"]].copy()
    floors["floor"] = [detection_floor(r.m,r.n,r.pi_plan) for r in floors.itertuples()]
    floors = floors.sort_values("floor")
    pd.testing.assert_frame_equal(floors.reset_index(drop=True), pd.read_csv(MASTER/"detection_floors.csv"))
    table("floors_table","floors",r"Detector-exclusive probability floors for admitted VAR-residual cells.",
          ["Benchmark","$m$","$n$",r"$\pi_{\rm plan}$","$p^*$"],
          [(r.dataset,r.m,r.n,number(r.pi_plan),number(r.floor)) for r in floors.itertuples()], "lrrrr")
    return admitted


def auxiliary_tables(pair_source):
    scale = pd.read_csv(ROOT/"manuscripts/is/figures/benchmark_scale.csv")
    table("scale_table","scale",r"Benchmark inventory. Dimensions are medians across files. "
          r"Segments are label runs of at least 30 rows. TAO supplies no audit cell.",
          ["Benchmark","Files","Rows","Dim.","Segments",r"Anomaly rate (\%)"],
          [(r.dataset,r.files,f"{r.rows:,}".replace(",",r"{,}"),int(r.dim_median),r.segments,r.anomaly_rate)
           for r in scale.itertuples()], "lrrrrr")
    paired = pd.read_csv(pair_source)
    table("lengthmatch_table","lengthmatch","",
          ["Benchmark","Pairs","Segment hits","Benign hits",r"$\hat\Delta$ [95\% CI]","Verdict"],
          [(r.dataset,r.pairs,r.seg_only,r.ben_only,
            "degenerate" if r.pairs<30 or r.ci_lo==r.ci_hi or r.verdict=="DEGENERATE" else
            f"{r.delta:+.3f} [{r.ci_lo:+.3f},{r.ci_hi:+.3f}]",
            "--" if r.pairs<30 or r.ci_lo==r.ci_hi else
            {"ADEQUATE":"supported","INSUFFICIENT":"excluded","INCONCLUSIVE":"undecided","DEGENERATE":"--"}[r.verdict])
           for r in paired.itertuples()], "lrrrrl", fragment=True)
    bench = pd.read_csv(MASTER/"bench_mps.csv")
    table("bench_mps_table","benchmps",r"BENCH-MPS v1 and v3. The v3 size was fixed before scoring from the confidence width required at the v1 gain. "
          r"Intervals resample series within each version. Recall counts structural segments. Window Rank-LR uses window calibration. "
          r"Other rows use endpoint quantiles. Diagnostic intervals are descriptive. Trained methods used one epoch per v1 series.",
          ["Detector","Exclusive segments","Exclusive benign",r"$\hat\Delta$ [95\% CI]","Claim verdict","Recall"],
          [((r.family if r.family.startswith("v3 ") else "v1 " + r.family),f"{r.X}/{r.m}",f"{r.K}/{r.n}",
            f"{r.delta:+.3f} [{r.lo:+.3f},{r.hi:+.3f}]",
            r.verdict,rf"{100*r.hits/r.structural:.1f}\%") for r in bench.itertuples()],
          "lccccc",resize=True)
    sim = pd.read_csv(ROOT/"results/p10_classical/simulation.csv")
    cols = ["two-prop","fisher","bat","plugin"]
    table("size_table","size",r"Simulated size and power for four tests under independent sampling.",
          ["Procedure","$z$-test","Fisher","Split bound","Plug-in"],
          [("Worst null size", *[f"{v:.3f}" for v in sim.loc[sim.delta==0,cols].max()]),
           ("Mean alternative power", *[f"{v:.3f}" for v in sim.loc[sim.delta>0,cols].mean()])], "lcccc")
    return bench, scale


if __name__ == "__main__":
    SECTIONS.mkdir(exist_ok=True)
    window_table()
    public_tables(pd.read_csv(MASTER/"cells.csv"))
    auxiliary_tables(MASTER/"paired/by_dataset_pair_bootstrap.csv")
    print(f"Ten manuscript tables written to {SECTIONS.name}")
