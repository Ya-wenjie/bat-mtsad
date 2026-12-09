"""Read the frozen independent test manifest, verify trajectories and replay scores at fixed cuts."""
import hashlib
import os
import sys
from pathlib import Path

os.environ["OPENBLAS_NUM_THREADS"] = "1"
import numpy as np
import pandas as pd
from scipy.signal import lfilter

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/"experiments/bench_mps"))
sys.path.append(str(ROOT/"prototypes"))
from build_bench_mps_v2 import var_matrix, sigma_pair, draw
from oracle_known_parameters import score
from benchmark_adequacy_test import smooth_marginal

OUT = ROOT/"manuscripts/is/figures/source"
FIT, CAL, START = 1941, 2841, 2969


def check(x, digest):
    if hashlib.sha256(np.ascontiguousarray(x).tobytes()).hexdigest() != digest:
        raise ValueError("Frozen trajectory fingerprint mismatch")


def replay(row, *, budget=False):
    pars, train, noise, inj = [np.random.default_rng(int(seed)) for seed in
        (row.parameter_seed, row.train_seed, row.seed, row.intervention_seed)]
    a = var_matrix(pars)
    s0,s1 = sigma_pair(pars)
    fit = draw(train,FIT,a,s0)
    check(fit,row.train_sha256)
    e = noise.normal(size=(6470,20))
    innovations = e @ np.linalg.cholesky(s0).T
    check(innovations,row.background_innovations_sha256)
    starts = 2941+456*np.arange(8)
    for l in starts[::2]:
        innovations[l:l+100] = e[l:l+100] @ np.linalg.cholesky(s1).T
    x = np.column_stack([lfilter([1],[1,-phi],innovations[:,j]) for j,phi in enumerate(a.diagonal())])
    shifted = []
    for l in starts[1::2]:
        cols = inj.choice(20,3,replace=False)
        x[l:l+100,cols] += inj.uniform(2,4)*x[:,cols].std(0)
        shifted.append(cols)
    check(x,row.observed_sha256)
    ref_input = x.copy()
    ref_input[:FIT] = fit
    scores = np.vstack([score(x,a,s0,s1), smooth_marginal(ref_input,FIT)])
    cuts = np.array([row.pair0_A_cut,row.pair0_M_cut])
    flags = scores > cuts[:,None]
    mask = np.isfinite(scores).all(axis=0)
    seg = [(max(START,l),l+100) for l in starts]
    ben = [(l+228,l+328) for l in starts[:-1]]
    if budget:
        inn = np.abs(x[1:,0]-a[0,0]*x[:-1,0])/np.sqrt(s0[0,0])
        cs = np.r_[0,inn.cumsum()]
        streams = [*scores,np.r_[np.full(128,np.nan),(cs[128:]-cs[:-128])/128]]
        normal = np.arange(len(x)) >= START
        for start in starts:
            normal[start:start+100] = False
        records = []
        for index,(left,right) in enumerate([(0,1),(2,1),(0,2)]):
            cuts = [getattr(row,f'pair{index}_{side}_cut') for side in ('A','M')]
            values = np.stack([streams[left],streams[right]])
            shared = normal & np.isfinite(values).all(axis=0)
            hits = values > np.array(cuts)[:,None]
            rec = dict(series=row.series,pair=index,rows=shared.sum(),A=hits[0,shared].sum(),M=hits[1,shared].sum())
            inside = np.zeros_like(shared)
            for lo,hi in ben:
                inside[lo:hi] = True
            sampled = shared & inside
            rec.update(sampled_rows=sampled.sum(),sampled_A=hits[0,sampled].sum(),sampled_M=hits[1,sampled].sum())
            for kind,spans in [('labelled',seg),('benign',ben)]:
                win = np.stack([hits[:,lo:hi].any(axis=1) for lo,hi in spans])
                for key,vec in [('A',win[:,0]),('M',win[:,1]),('exclusive',win[:,0]&~win[:,1])]:
                    assert vec.sum()==getattr(row,f'pair{index}_{kind}_{key}')
                    rec[kind+'_'+key] = vec.sum()
            records.append(rec)
        return records
    records = {}
    for kind, spans in [("labelled",seg),("benign",ben)]:
        native = np.array([flags[:,l:r].any(axis=1) for l,r in spans])
        assert (native[:,0] & ~native[:,1]).sum() == getattr(row,"pair0_"+kind+"_exclusive")
        hits = np.array([flags[:,l:r][:,mask[l:r]].any(axis=1) for l,r in spans])
        records[kind] = int((hits[:,0]&~hits[:,1]).sum())
        indices = np.concatenate([np.arange(l,r) for l,r in spans])
        indices = indices[mask[indices]]
        records[kind+"_points"] = len(indices)
        records[kind+"_A"] = int(flags[0,indices].sum())
        records[kind+"_M"] = int(flags[1,indices].sum())
    struct = [(l,r) for l,r in seg[::2]]
    wins = [w for w in struct if flags[0,slice(*w)].any() and not flags[1,slice(*w)].any()]
    losses = [w for w in struct if not flags[0,slice(*w)].any()]
    false = [w for w in ben if flags[0,slice(*w)].any() and not flags[1,slice(*w)].any()]
    case = None
    if wins and losses and false:
        case = dict(x=x, s0=s0,s1=s1, phi=a.diagonal(), scores=scores,cuts=cuts,
            starts=starts, shifted=shifted, windows=[wins[0],losses[0],false[0]],series=int(row.series))
    return records,case


def main():
    manifest = ROOT/"work/v3_rootcause/independent_trajectory_manifest.csv"
    if not manifest.exists():
        manifest = ROOT/"submission/oracle/independent_trajectory_manifest.csv"
    records = []
    saved = False
    for row in pd.read_csv(manifest).query("role=='oracle_test'").itertuples():
        rec,case = replay(row)
        records.append(dict(series=int(row.series),**rec))
        if not saved and case:
            np.savez_compressed(OUT/"v2_case.npz",**case)
            saved = True
    assert len(records)==120 and saved
    pd.DataFrame(records).to_csv(OUT/"v2_common.csv",index=False)


if __name__ == "__main__":
    main()

