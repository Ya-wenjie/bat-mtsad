"""Regenerate all manuscript tables and numerical summaries from their evidence sources."""
from decimal import Decimal, ROUND_HALF_UP
from pathlib import Path

import pandas as pd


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
        audits.append((r.family, r.dataset, f"{r.contributing_files}/{r.files}" + (r"$^\dagger$" if r.few_files else ""), r.m, r.n, r.X, r.K, number(r.delta,"+.3f"),
                       number(r.p_holm,".2g"), "Yes" if r.reportable else "No: "+reason))
    table("audit_table", "audit", r"Admission audit. $X$ and $K$ count detector-exclusive hits. "
          r"File counts show contributing/audited files. A dagger marks fewer than ten contributing files: intervals are unreliable and admitted verdicts provisional. Holm values adjust Fisher tests across admitted cells. "
          r"Calibration denotes an unusable split, budget a severe point-budget failure, and checkpoint evaluation-based model selection.",
          ["Detector","Benchmark","Files","$m$","$n$","$X$","$K$",r"$\hat\Delta$","Holm","Admitted"],
          audits, "llrrrrrrrl", resize=True)
    table("main_effects", "main", r"Primary gain estimates and 95\% file-bootstrap intervals. A dagger marks an unreliable interval and a provisional verdict.",
          ["Detector","Benchmark","Files",r"$\hat\Delta$","File bootstrap CI","Claim verdict"],
          [(r.family,r.dataset,r.contributing_files,number(r.delta,"+.3f"),interval(r) + (r"$^\dagger$" if r.few_files else ""),r.quoted_verdict)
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
    floors = pd.read_csv(MASTER/"detection_floors.csv")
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


def oracle_table():
    routes = pd.read_csv(ROOT/"oracle/confirmatory_bat_results.csv").set_index("route")
    rows = []
    for route, name in [("v2 oracle vs BAT marginal", "Oracle / marginal"),
                        ("v2 oracle vs fixed channel 0", "Oracle / fixed"),
                        ("fixed channel 0 vs BAT marginal", "Fixed / marginal")]:
        r = routes.loc[route]
        def disjoint(prefix):
            joint = r[prefix+"_both"]
            return "/".join(str(r[prefix+k]-joint) for k in ("_A", "_M")) + f"/{joint}"
        rates = f"{100*r.benign_A/r.benign_n:.1f}/{100*r.benign_M/r.benign_n:.1f}"
        verdict = {"SUPPORTED_ON_INDEPENDENT_TEST": "Supported", "VALID_BUT_EXCLUDED": "Excluded"}[r.status]
        rows.append((name, disjoint("labelled"), disjoint("benign"), rates,
                     f"{100*r.gain:.1f} [{100*r.lo:.1f},{100*r.hi:.1f}]", verdict))
    table("oracle_table", "indoracle",
          r"Independent v2 confirmation (120 trajectories). Counts are $A$ only/$M$ only/both "
          r"for 960 labelled segments and 840 benign windows. Evaluation rates count all benign "
          r"windows hit by each detector. At the strict 99th-percentile calibration cutoff, "
          r"distinct scores imply 8/772 endpoints (1.04\%) per path for oracle and fixed channel "
          r"and 1/97 (1.03\%) for the marginal reference. Calibration exceedances and evaluation "
          r"point rates were not logged. Gain and trajectory intervals are in percentage points.",
          ["$A$ / $M$", "Labelled", "Benign", r"Eval.\ $A/M$ (\%)", r"Gain [95\% CI]", "Verdict"],
          rows, "lccccc", resize=True)


def coverage_table():
    coverage = pd.read_csv(MASTER/"cluster_coverage.csv")
    grid = coverage.pivot(index="rho", columns="files", values="coverage")
    table("coverage_table", "coverage",
          r"Coverage (\%) of the nominal 95\% paired-file percentile interval by "
          r"within-file correlation $\rho$ and independent file count $G$.",
          [r"$\rho$"] + [f"$G={g}$" for g in grid.columns],
          [(f"{rho:g}", *[f"{100*x:.2f}" for x in row]) for rho, row in grid.iterrows()],
          "rrrrrr")


def rule_table():
    sim = pd.read_csv(MASTER/"rule_simulation.csv")
    rows = []
    for truth, group in sim.groupby("truth"):
        counts = group[["supported", "excluded", "undecided"]].sum()
        rates = [Decimal(100 * int(n)) / int(group.replicates.sum()) for n in counts]
        rows.append((f"{100*truth:g}", *[v.quantize(Decimal(".01"), rounding=ROUND_HALF_UP) for v in rates]))
    table("rule_table", "rule",
          r"Verdicts for a five-point gain using 95\% Newcombe intervals. Each row pools 2,000 "
          r"independent-binomial trials per admitted cell (28,000 total), with $m=31$--2071 "
          r"labelled segments, $n=22$--1662 benign windows and observed benign exclusive rates of 0--26.3\%.",
          ["True gain (points)", r"Supported (\%)", r"Excluded (\%)", r"Undecided (\%)"],
          rows, "rrrr")


if __name__ == "__main__":
    SECTIONS.mkdir(exist_ok=True)
    coverage_table()
    rule_table()
    oracle_table()
    window_table()
    public_tables(pd.read_csv(MASTER/"cells.csv"))
    auxiliary_tables(MASTER/"paired/by_dataset_pair_bootstrap.csv")
    print(f"Thirteen manuscript tables written to {SECTIONS.name}")
