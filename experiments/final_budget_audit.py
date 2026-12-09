"""Read-only checks on frozen records. Never refit a residual detector."""
import argparse
import numpy as np
import pandas as pd
from figure_endpoint_audit import DATA, FILES, MASTER, ROOT, audit_windows, catch_files, smooth_marginal

OUT = ROOT/'work/final_audit'


def public():
    cells = pd.read_csv(MASTER/'cells.csv').query('reportable')
    archives = dict(catch_files())
    records = []
    for family,names in cells.groupby('family'):
        files = pd.read_csv(MASTER/'per_file'/FILES[family])
        for file in files[files.dataset.isin(names.dataset)].itertuples():
            frame = pd.read_csv(DATA/file.file)
            labels = frame.pop('Label').to_numpy()
            raw = np.nan_to_num(frame.to_numpy(float))
            train = int(file.file.split('_tr_')[1].split('_')[0])
            rows = np.arange(len(labels))
            assert file.calibration_end==train+900 and file.evaluation_start==train+1028
            catch = family=='CATCH'
            if not catch and raw.shape[1]>30:
                raw = raw[:,np.sort(np.argsort(raw[:train].var(axis=0))[::-1][:30])]
            scale = raw[:train].std(axis=0)
            ref = smooth_marginal(raw,train)
            np.testing.assert_array_equal(np.isfinite(ref),(rows>=127)&(rows%8==7)&(rows<len(rows)-1))
            calibration = slice(train+128,train+900-(63 if catch else 0))
            cut = np.nanquantile(ref[calibration],.99)
            mf = ref>cut
            region = (np.arange(len(ref))>=file.evaluation_start)&(labels==0)
            mask = region & np.isfinite(ref)
            seg,ben = audit_windows(labels,file.evaluation_start)
            for spans,prefix in [(seg,'seg'),(ben,'ben')]:
                assert sum(mf[lo:hi].any() for lo,hi in spans)==getattr(file,prefix+'_M_only')+getattr(file,prefix+'_both'),file.file
            rec = dict(family=family,dataset=file.dataset,file=file.file,train=train,start=file.evaluation_start,
                zero_sd=(scale==0).sum(),min_sd=scale.min(),mcut=cut,M=mf[mask].sum(),Mn=mask.sum(),
                n=len(ben),Aw=file.ben_S_only+file.ben_both,Mw=file.ben_M_only+file.ben_both,K=file.ben_S_only)
            if catch:
                score = np.load(archives[file.file]); assert len(score)==len(labels)
                acut = np.nanquantile(score[calibration],.99)
                af = score>acut
                valid = region & np.isfinite(score)
                shared = valid & mask
                assert valid.sum()==file.benign_score_rows and af[valid].sum()==file.benign_point_alarms
                for spans,prefix in [(seg,'seg'),(ben,'ben')]:
                    only = sum(af[lo:hi].any() and not mf[lo:hi].any() for lo,hi in spans)
                    both = sum(af[lo:hi].any() and mf[lo:hi].any() for lo,hi in spans)
                    assert (only,both)==(getattr(file,prefix+'_S_only'),getattr(file,prefix+'_both'))
                rec.update(acut=acut,A=af[valid].sum(),An=valid.sum(),common_A=af[shared].sum(),common_M=mf[shared].sum(),common_n=shared.sum())
                if file.file.startswith('171_'):
                    np.savez_compressed(OUT/'temporal.npz',channels=raw[:,[0,1]],fields=frame.columns[:2].to_numpy(dtype=str),
                        A=score,M=ref,cuts=[acut,cut],seg=seg,ben=ben,start=file.evaluation_start,X=file.seg_S_only,K=file.ben_S_only)
            records.append(rec)
    details = pd.DataFrame(records)
    details.to_csv(OUT/'files.csv',index=False)
    totals = details.groupby(['family','dataset'])[['A','An','M','Mn','Aw','Mw','K','n','common_A','common_M','common_n']].sum(min_count=1)
    totals['strict'] = ['fail' if row.M/row.Mn>.30 or row.A/row.An>.30 else 'unverified' if pd.isna(row.A) else 'pass' for row in totals.itertuples()]
    totals.to_csv(OUT/'public.csv'); print(totals.to_string())


def oracle():
    from figure_v2_replay import replay
    manifest = ROOT/'work/v3_rootcause/independent_trajectory_manifest.csv'
    if not manifest.exists():
        manifest = ROOT/'submission/oracle/independent_trajectory_manifest.csv'
    paths = pd.read_csv(manifest).query("role=='oracle_test'")
    assert len(paths)==paths.series.nunique()==120
    rows = pd.DataFrame([rec for path in paths.itertuples() for rec in replay(path,budget=True)])
    rows.to_csv(OUT/'oracle.csv',index=False); print(rows.groupby('pair').sum().to_string())


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('cohort',choices=['public','oracle'])
    OUT.mkdir(parents=True,exist_ok=True)
    {'public':public,'oracle':oracle}[parser.parse_args().cohort]()
