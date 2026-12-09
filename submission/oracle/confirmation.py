"""P3 development replay followed by a precommitted P4 and conditional P5."""
from audit import (np,pd,OUT,ROOT,BASE,EXP,FIT,CAL,GRID,LIB,WIDTH,START,sys,hashlib,json,
                   synthetic_background,build_series,scores,spans,rowhits,nuisance,digest,save,overlap)
from benchmark_adequacy_test import smooth_marginal
import build_bench_mps_v2 as v2
sys.path.append(str(ROOT/'experiments/bench_mps'))
from oracle_known_parameters import score as oracle
from scipy.signal import lfilter
from datetime import datetime,timezone
from pathlib import Path

N=6470
P4=240
P5=120
DEV=120
B=4000
inventory=[]
def rng(seed):
    return np.random.default_rng(seed)
def fingerprint(x):
    return hashlib.sha256(np.ascontiguousarray(x).tobytes()).hexdigest()
class Innovations:
    """Replay v3 coupling draws, replacing only the matrix of innovations."""
    def __init__(self,seed):
        self.params=rng(20261209)
        self.noise=rng(seed)
        self.random=self.params.random
    def normal(self,*args,**kwargs):
        return (self.noise if 'size' in kwargs else self.params).normal(*args,**kwargs)
def bg(role,seed):
    x=synthetic_background(Innovations(seed))
    inventory.append(dict(route='v3',role=role,seed=seed,background_sha256=fingerprint(x)))
    return x
def score_with_ref(x,train):
    xx=x.astype(np.float32,copy=True)
    xx[:FIT]=train
    return scores(xx)
def independent_cut(train,role,start):
    pool=[]
    for i in range(32):
        s=score_with_ref(bg(role,start+i),train)
        pool.append(s[:,GRID[(GRID>=FIT+WIDTH)&(GRID<CAL)]])
    return np.quantile(np.concatenate(pool,axis=1),.99,axis=1)
def record(s,t,y,segs,bursts,history=127):
    windows=spans(y,segs,history)
    for a,b,k in windows:
        ep=np.flatnonzero(np.isfinite(s[0,a:b]))+a
        assert len(ep) and ep.min()-history>=CAL
        if k=='benign':
            assert not y[ep.min()-history:ep.max()+1].any()
    hits=rowhits(s,t,windows,bursts,history)
    out={}
    for group in ['labelled','struct','margin','benign','pure','nuisance']:
        rows=[h for h in hits if h['kind']==group or h['subset']==group or (group=='labelled' and h['kind']!='benign')]
        for key in ['A','M','both','exclusive']:
            out[group+'_'+key]=sum(h[key] for h in rows)
        out[group+'_n']=len(rows)
    return dict(A_cut=t[0],M_cut=t[1],**out)
def independent_v3(role,start,n,train,t):
    rows=[]
    for i in range(n):
        normal=bg(role,start+i)
        rr=rng(start+1000+i)
        x,y,segs,_,_=build_series(normal,rr,9,.4,2 if rr.random()<.15 else 0)
        rec=record(score_with_ref(x,train),t,y,segs,nuisance(x,normal,y))
        inventory[-1].update(intervention_seed=start+1000+i,observed_sha256=fingerprint(x),**rec)
        rows.append(rec)
    return pd.DataFrame(rows)
def summary(df,route):
    s=df.drop(columns=['A_cut','M_cut']).sum()
    pair=df[['labelled_exclusive','benign_exclusive']].to_numpy()/[8,7]
    assert (df.labelled_n==8).all() and (df.benign_n==7).all()
    gain=pair[:,0]-pair[:,1]
    lo,hi=np.quantile(gain[rng(17209).integers(len(df),size=(B,len(df)))].mean(axis=1),[.025,.975])
    status=('INVALID_COMPARISON' if pair[:,1].mean()>.30 else 'SUPPORTED_ON_INDEPENDENT_TEST' if lo>.05 else 'VALID_BUT_EXCLUDED' if hi<.05 else 'VALID_BUT_UNDECIDED')
    return dict(route=route,series=len(df),**s.to_dict(),gain=gain.mean(),lo=lo,hi=hi,status=status,openonlinetsad_commit=LIB)
def power(dev):
    rr=rng(17210)
    gains=(dev.labelled_exclusive/8-dev.benign_exclusive/7).to_numpy()
    rates=dev.benign_exclusive.to_numpy()/7
    passed=0
    for _ in range(500):
        ids=rr.integers(len(dev),size=P4)
        boot=gains[ids][rr.integers(P4,size=(B,P4))].mean(axis=1)
        passed+=int(rates[ids].mean()<=.30 and np.quantile(boot,.025)>.05)
    p=passed/500
    return dict(independent_dev=len(dev),planned_test=P4,trials=500,cluster_bootstraps=B,seed=17210,
        development_gain=gains.mean(),dev_benign_rate=rates.mean(),support_trials=passed,claim_power=p,
        mc_se=(p*(1-p)/500)**.5,target=.80,target_met=p>=.80,openonlinetsad_commit=LIB)
def oracle_route():
    rows=[[],[],[]]
    for i in range(P5):
        seeds=[810000+j*1000+i for j in range(5)]
        pars,train,cal,noise,inj=map(rng,seeds)
        a=v2.var_matrix(pars); s0,s1=v2.sigma_pair(pars)
        np.testing.assert_allclose(np.diag(s0),np.diag(s1))
        fit=v2.draw(train,FIT,a,s0)
        norm=v2.draw(cal,N,a,s0)
        label=np.zeros(N,np.int8)
        e=noise.normal(size=(N,20))
        spans2=[(2941+456*j,3041+456*j,'margin' if j%2 else 'struct') for j in range(8)]
        cov1=np.zeros(N,bool)
        for l,r,k in spans2:
            label[l:r]=1
            cov1[l:r]=k=='struct'
        both=e@np.linalg.cholesky(s0).T
        normal_hash=fingerprint(both)
        both[cov1]=e[cov1]@np.linalg.cholesky(s1).T
        # Single continuous recursion for each scalar AR, including both seams.
        x=np.column_stack([lfilter([1],[1,-phi],both[:,j]) for j,phi in enumerate(np.diag(a))])
        np.testing.assert_allclose(x[1:]-x[:-1]@a.T,both[1:],atol=1e-12)
        for l,r,k in spans2:
            if k=='margin':
                cols=inj.choice(20,3,replace=False)
                x[l:r,cols]+=inj.uniform(2,4)*x[:,cols].std(0)
        def streams(z):
            inn=z[1:,0]-a[0,0]*z[:-1,0]
            cs=np.r_[0,np.cumsum(np.abs(inn)/np.sqrt(s0[0,0]))]
            single=np.r_[np.full(128,np.nan),(cs[128:]-cs[:-128])/128]
            xx=z.copy(); xx[:FIT]=fit
            return np.stack([oracle(z,a,s0,s1),smooth_marginal(xx,FIT),single])
        cuts=np.nanquantile(streams(norm)[:,FIT+128:CAL],.99,axis=1)
        ss=streams(x)
        item=dict(route='v2',role='oracle_test',series=i,parameter_seed=seeds[0],train_seed=seeds[1],
            cal_seed=seeds[2],seed=seeds[3],intervention_seed=seeds[4],background_innovations_sha256=normal_hash,
            observed_sha256=fingerprint(x),train_sha256=fingerprint(fit),cal_sha256=fingerprint(norm))
        for j,pair in enumerate([[0,1],[2,1],[0,2]]):
            rec=record(ss[pair],cuts[pair],label,spans2,[],128)
            rows[j].append(rec)
            item.update({'pair'+str(j)+'_'+k:v for k,v in rec.items()})
        inventory.append(item)
    return [summary(pd.DataFrame(rr),name) for rr,name in zip(rows,['v2 oracle vs BAT marginal','fixed channel 0 vs BAT marginal','v2 oracle vs fixed channel 0'])]
def main():
    if (OUT/'frozen_confirmation_protocol.json').exists():
        raise RuntimeError('Confirmation already frozen; no automatic repeat')
    arch=ROOT/'data/bench_mps_v3/series'
    original=synthetic_background(rng(20261209))
    train=original[:FIT].astype(np.float32)
    repcut=independent_cut(train,'repair_calibration',710000)
    repaired=[]
    for path in sorted(arch.glob('*.npz')):
        with np.load(path) as z:
            x,y,segs=z['X'],z['label'],z['segments']
        repaired.append(dict(series=path.stem,**record(scores(x),repcut,y,segs,nuisance(x,original,y))))
    def keep_development(df,name):
        path=OUT/name
        if path.exists():
            pd.testing.assert_frame_equal(pd.read_csv(path),df,check_dtype=False)
        else:
            df.to_csv(path,index=False,mode='x')
    keep_development(pd.DataFrame(repaired).assign(openonlinetsad_commit=LIB),'repaired_v3_results.csv')
    train=bg('training',720000)[:FIT].astype(np.float32)
    t=independent_cut(train,'calibration',730000)
    dev=independent_v3('development',740000,DEV,train,t)
    p=power(dev)
    keep_development(pd.DataFrame([p]),'claim_power_analysis.csv')
    save('frozen_confirmation_protocol.json',dict(time_utc=datetime.now(timezone.utc).isoformat(),openonlinetsad_commit=LIB,
        release='bb52520603b788f342697860cf5cb4f0874480f8',code_sha256={str(q.relative_to(ROOT)):digest(q) for q in [
            Path(__file__),OUT/'audit.py',EXP/'benchmark_adequacy_test.py',EXP/'bench_mps/build_bench_mps.py',
            BASE/'prototypes/build_bench_mps_v2.py',ROOT/'experiments/bench_mps/oracle_known_parameters.py']},
        historical_matrix_seed=20261209,innovation_model='same fixed v3 VAR, independent innovations per seed',
        v3_train_seed=720000,v3_calibration_seeds=[730000,730031],v3_dev_seed_start=740000,v3_test_seed_start=760000,
        v3_intervention_seed_offset=1000,v3_test_size=P4,v2_test_size=P5,oracle_seeds='810000+1000*j+i for parameter, training, calibration, innovations, injections respectively',
        endpoints='v3 127+8k, 128 observations. v2 LRT and fixed channel daily with AR lookback 128. BAT marginal original stride.',
        windows='[a,b), original seven gap windows, guard=max(128, raw lookback), first event truncated at 2969. Include nuisance in primary totals.',
        threshold='strict > 99th percentile normal endpoints; v3 pooled 32 independent calibration slices [2069,2841), v2 one independent normal path per parameter draw, same slice',
        v3_cutoffs=t.tolist(),repair_cutoffs=repcut.tolist(),alpha=.05,delta_min=.05,target_power=.8,power=p,
        primary='A-only labelled/all labelled minus A-only benign/all benign against historical smooth_marginal. Admission K/n <= .30.',
        interval='whole trajectory percentile bootstrap, 4000 draws, seed 17209. Require lower > .05 for support; upper < .05 excludes.',
        stop='one v3 test. If unsupported, one v2 known-parameter oracle positive-control test. Single-channel comparisons secondary. Decision applies to last primary route evaluated; route-specific nominal intervals.',
        oracle='original v2 parameter law, 4/4 alternating, continuous diagonal AR with innovation covariance switch, fixed-channel 0 mean absolute standardized innovations; observation shifts on 3 channels of marginal events'))
    print('Frozen; development power',p,flush=True)
    test=independent_v3('confirmation',760000,P4,train,t)
    results=[summary(test,'v3 conditional vs BAT marginal')]
    test.to_csv(OUT/'v3_confirmation_per_series.csv',index_label='series',mode='x')
    primary=results[0]
    if primary['status']!='SUPPORTED_ON_INDEPENDENT_TEST':
        extra=oracle_route()
        results.extend(extra); primary=extra[0]
    pd.DataFrame(inventory).assign(openonlinetsad_commit=LIB).to_csv(OUT/'independent_trajectory_manifest.csv',index=False,mode='x')
    pd.DataFrame(results).to_csv(OUT/'confirmatory_bat_results.csv',index=False,mode='x')
    (OUT/'final_scientific_decision.md').open('x').write(primary['status']+'\n')
    print(results,flush=True)
if __name__=='__main__':
    main()

