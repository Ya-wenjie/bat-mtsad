"""BAT 1.2: reproduce public budget decisions and oracle contrasts from frozen counts."""
from pathlib import Path
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent


def verify():
    files = pd.read_csv(HERE/'files.csv')
    assert not files.duplicated(['family','file']).any()
    public = pd.read_csv(HERE/'public.csv').set_index(['family','dataset'])
    counts = files.groupby(['family','dataset'])[list(public.columns.drop('strict'))].sum(min_count=1)
    pd.testing.assert_frame_equal(counts,public.drop(columns='strict'),check_dtype=False)
    statuses = np.select([counts.M/counts.Mn>.30,counts.A/counts.An>.30,counts.A.isna()],['fail','fail','unverified'],default='pass')
    np.testing.assert_array_equal(statuses,public.strict)
    assert (statuses=='fail').sum()==12 and (statuses=='unverified').sum()==2
    assert (counts.M/counts.Mn>.01).all()
    for dataset, expected in [('CATSv2',[960,92917,131990]),('SWaT',[3940,35008,35209])]:
        np.testing.assert_array_equal(counts.loc[('CATCH',dataset),['common_A','common_M','common_n']],expected)
    rows = pd.read_csv(HERE/'oracle.csv')
    assert not rows.duplicated(['series','pair']).any() and rows.groupby('pair').size().tolist()==[120]*3
    oracle = rows.groupby('pair').sum()
    np.testing.assert_array_equal(oracle[['A','M','rows']],[[4787,7569,40440],[3046,7569,40440],[39198,24799,327480]])
    np.testing.assert_array_equal(oracle.loc[0,['sampled_A','sampled_M','sampled_rows']],[593,378,10080])
    oracle['exclusive_pp'] = 100*(oracle.labelled_exclusive/960-oracle.benign_exclusive/840)
    oracle['net_pp'] = 100*((oracle.labelled_A-oracle.labelled_M)/960-(oracle.benign_A-oracle.benign_M)/840)
    print(public.to_string(), '\n',public.strict.value_counts().to_dict())
    print(oracle[['A','M','rows','exclusive_pp','net_pp']].to_string())
    return public,oracle


def tables(destination, master, confirmation):
    public,oracle = verify()
    cells = pd.read_csv(master).query('reportable')
    assert set(public.index)==set(zip(cells.family,cells.dataset))
    lines=[r'\begin{tabular}{llrrrrrrrl}',r'\toprule',r'Detector & Benchmark & $X/M$ only & Seg. net & Adj. net & McNemar $p$ & Point $A/M$ & Window $A/M/K$ & $n$ & Strict \\',r'\midrule']
    def pct(num,den):
        return '--' if pd.isna(num) else f'{100*num/den:.1f}'
    for cell in cells.itertuples():
        row=public.loc[(cell.family,cell.dataset)]
        lines.append(' & '.join([cell.family,cell.dataset,f'{cell.X}/{cell.M_only}',f'{cell.d_net:+.3f}',f'{cell.d_net_adjusted:+.3f}',f'{cell.mcnemar_p:.2g}',pct(row.A,row.An)+'/'+pct(row.M,row.Mn),'/'.join(pct(row[key],row.n) for key in ['Aw','Mw','K']),str(int(row.n)),row.strict])+r' \\')
    (destination/'netgain_table.tex').write_text('\n'.join(lines+[r'\bottomrule',r'\end{tabular}'])+'\n',encoding='utf8')
    ci=pd.read_csv(confirmation).set_index('route')
    lines=[r'\begin{table}[htbp]\centering\small',r'\caption{Independent v2 confirmation: native $A$ only/$M$ only/both hits (960 labelled, 840 benign); inclusive benign window rates; exclusive gain with trajectory interval and overall benign-adjusted net gain (points). Verdicts test exclusive gain only.}',r'\label{tab:indoracle}\resizebox{\linewidth}{!}{\begin{tabular}{lcccrrl}\toprule',r'$A$ / $M$ & Labelled & Benign & Window $A/M$ (\%) & Exclusive [95\% CI] & Net & Verdict \\ \midrule']
    for idx,name,route in [(0,'Oracle / marginal','v2 oracle vs BAT marginal'),(2,'Oracle / fixed','v2 oracle vs fixed channel 0'),(1,'Fixed / marginal','fixed channel 0 vs BAT marginal')]:
        row=oracle.loc[idx]; frozen=ci.loc[route]; assert np.isclose(row.exclusive_pp,100*frozen.gain)
        def hits(kind):
            left,right,exclusive=(int(row[kind+'_'+key]) for key in ['A','M','exclusive'])
            both=left-exclusive
            return f'{exclusive}/{right-both}/{both}'
        lines.append(' & '.join([name,hits('labelled'),hits('benign'),pct(row.benign_A,840)+'/'+pct(row.benign_M,840),f'{row.exclusive_pp:+.1f} [{100*frozen.lo:.1f},{100*frozen.hi:.1f}]',f'{row.net_pp:+.1f}','Supported' if frozen.lo>.05 else 'Excluded'])+r' \\')
    (destination/'oracle_table.tex').write_text('\n'.join(lines+[r'\bottomrule\end{tabular}}\end{table}'])+'\n',encoding='utf8')


if __name__=='__main__':
    verify()
