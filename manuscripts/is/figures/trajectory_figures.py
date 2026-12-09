"""Render BAT release 1.1 from archived figure inputs. Run from any directory."""
from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

OUT = Path(__file__).resolve().parent
ROOT = OUT.parents[2]
sys.path.insert(0,str(ROOT/"experiments"))
from bat_power import detection_floor

SOURCE = OUT/"source"
BLUE, ORANGE = "#135C89", "#A34513"
plt.rcParams.update({"font.family":"Times New Roman","font.size":9,"pdf.fonttype":42,
    "svg.fonttype":"none","axes.spines.top":False,"axes.spines.right":False,
    "axes.titlelocation":"left","axes.titlesize":10,"axes.labelsize":9,"lines.linewidth":1})


def save(fig,name):
    for ext in ("svg","pdf","png"):
        fig.savefig(OUT/f"{name}.{ext}",dpi=600)
    plt.close(fig)


def motivation(z):
    x,starts=z["x"],z["starts"]
    cols=np.unravel_index(np.abs(z["s1"]-z["s0"]).argmax(),z["s1"].shape)
    assert set(cols).intersection(z["shifted"][0])
    fig=plt.figure(figsize=(6.45,3.55),layout="constrained")
    grid=fig.add_gridspec(2,4,width_ratios=[1,1,.9,.83])
    axes=np.array([[fig.add_subplot(grid[r,c]) for c in range(2)] for r in range(2)])
    variance=fig.add_subplot(grid[:,2])
    pre=z["s0"].diagonal()/(1-z["phi"]**2)
    post=z["s1"].diagonal()/(1-z["phi"]**2)
    np.testing.assert_allclose(pre,post)
    variance.plot(np.arange(len(pre)),pre,"o",mfc="none",mec=BLUE,ms=5,label="Benign")
    variance.plot(np.arange(len(pre)),post,"+",color=ORANGE,ms=4,label="Structural")
    variance.set(title="c   Marginal law",xlabel="Channel index",ylabel="Model variance",xticks=[0,10,19])
    variance.legend(frameon=False,fontsize=8)
    bound=max(np.abs(z[key]).max() for key in ('s0','s1'))
    for pos,(key,title) in enumerate([('s0','Normal'),('s1','Structural')]):
        ax=fig.add_subplot(grid[pos,3]); ax.set_aspect('equal')
        heat=ax.pcolormesh(z[key],cmap='RdBu_r',vmin=-bound,vmax=bound)
        ax.invert_yaxis(); ax.set(title=title,xticks=[],yticks=[])
        if pos:
            bar=fig.colorbar(heat,ax=ax,orientation='horizontal',ticks=[-bound,0,bound],format='%.1f',shrink=.95)
            bar.solids.set_rasterized(False)
    limits=(min(x[l-45:l+145,cols].min() for l in starts[:2])-.2,max(x[l-45:l+145,cols].max() for l in starts[:2])+.2)
    for j,(l,title) in enumerate([(starts[1],"a   Marginal shift"),(starts[0],"b   Covariance switch")]):
        t=np.arange(-45,145)
        for ax,col in zip(axes[:,j],cols):
            ax.set_ylim(limits)
            ax.axvspan(0,99,color=".89")
            ax.plot(t,x[t+l,col],color=BLUE,lw=.8)
            if j==0:
                ax.set_ylabel(f"Channel {col}")
        axes[0,j].set_title(title)
        axes[1,j].set_xlabel("Rows from onset")
    save(fig,"audit_motivation")


def temporal():
    z=np.load(ROOT/'work/final_audit/temporal.npz')
    fig,axes=plt.subplots(4,1,sharex=True,figsize=(6.4,3.65),layout="constrained")
    for ax in axes:
        for l,r in z["seg"]:
            ax.axvspan(l,r,color=".80",lw=0)
        for l,r in z["ben"]:
            ax.axvspan(l,r,facecolor="#E6F3FA",edgecolor=BLUE,lw=1)
            ax.axvspan(l-128,l,facecolor="#EACCB8",lw=0)
    start=int(z['start']); rows=np.arange(start,len(z['A']))
    for idx,ax in enumerate(axes[:2]):
        ax.plot(rows,z['channels'][rows,idx],color=BLUE,lw=.65); ax.set_ylabel(f'Sensor {idx}')
    for ax,key,cut in zip(axes[2:],['A','M'],z['cuts']):
        valid=rows if key=='A' else rows[rows%8==7]; ax.plot(valid,np.log10(z[key][valid]),lw=.6,color=BLUE)
        ax.axhline(np.log10(cut),color=ORANGE,ls='--'); ax.set_ylabel('log10 '+key)
        ax.set_yticks([0,8,16] if key=='A' else [0,4,8])
    axes[0].set_title(f"SWaT 171:  X = {int(z['X'])} / {len(z['seg'])} labelled;  K = {int(z['K'])} / {len(z['ben'])} benign")
    axes[-1].set(xlabel='Evaluation row (original file index)',xlim=(start,len(z['A'])))
    fig.legend(handles=[Patch(color='.80',label='Labelled'),Patch(color='#E6F3FA',label='Benign window'),Patch(color='#EACCB8',label='Left guard'),Line2D([],[],color=ORANGE,ls='--',label='Frozen cutoff')],loc='outside upper center',ncols=4,frameon=False,fontsize=8)
    save(fig,"audit_temporal")


def oracle_case(z):
    fig,axes=plt.subplots(4,3,sharex="col",figsize=(6.45,3.95),layout="constrained")
    i,j=np.unravel_index(np.abs(z["s1"]-z["s0"]).argmax(),z["s1"].shape)
    for k,((lo,hi),title) in enumerate(zip(z["windows"],["a   Exclusive hit","b   Oracle miss","c   Benign alarm"])):
        peak=lo+np.nanargmax(z['scores'][0,lo:hi]); t=np.arange(peak-24,peak+25)
        structural=np.zeros(len(t),bool)
        for start in z["starts"][::2]:
            structural |= (t>=start)&(t<start+100)
        for ax in axes[:,k]:
            ax.axvspan(max(0,t[0]-lo),min(hi-lo,t[-1]-lo),facecolor=".88",lw=0)
        a=axes[:,k]
        a[0].set_title(title)
        a[0].plot(t-lo,z["x"][t,i],color=BLUE,lw=.6)
        a[0].plot(t-lo,z["x"][t,j],color=ORANGE,ls="--",lw=.6)
        a[1].plot(t-lo,np.where(structural,z["s1"][i,j],z["s0"][i,j]),color=BLUE)
        for ax,s,cut in zip(a[2:],z["scores"],z["cuts"]):
            valid=np.isfinite(s[t])
            ax.plot(t[valid]-lo,s[t[valid]],'.-',ms=2,color=BLUE,lw=.85)
            ax.axhline(cut,color=ORANGE,ls="--",lw=1)
        a[-1].set_xlabel("Rows from window start",fontsize=8)
    for ax,y in zip(axes[:,0],[f"Ch. {i}, {j}","Covariance","Oracle LLR","Marginal"]):
        ax.set_ylabel(y)
    fig.legend(handles=[Line2D([],[],color=BLUE,label=f'Channel {i}'),Line2D([],[],color=ORANGE,ls='--',label=f'Channel {j}'),Patch(color='.88',label='Window'),Line2D([],[],color=BLUE,marker='.',label='Score'),Line2D([],[],color=ORANGE,ls='--',label='Cutoff')],loc='outside upper center',ncols=5,frameon=False,fontsize=8)
    save(fig,"audit_oracle_case")


def floors():
    cells=pd.read_csv(ROOT/"results/master/cells.csv").query("reportable")
    fig,axes=plt.subplots(2,4,sharex=True,sharey=True,figsize=(6.45,2.95),layout="constrained")
    styles={"VAR-res":(BLUE,"-"),"Cond-res":(ORANGE,"--"),"CATCH":("black",":")}
    for ax,(ds,group) in zip(axes.flat,cells.groupby("dataset")):
        ax.axhline(5,color='#666666',ls='-.',lw=.9)
        for r in group.itertuples():
            m=np.unique([16,32,64,128,256,512,r.m])
            floor=[100*(detection_floor(int(v),r.n,r.pi_plan)-r.pi_plan) for v in m]
            color,ls=styles[r.family]
            ax.plot(m,floor,color=color,ls=ls)
            ax.plot(r.m,floor[list(m).index(r.m)],"o",color=color,ms=3)
        ax.set_title(ds,fontsize=9)
        ax.set_xscale("log")
        ax.set_xticks([32,256,2048],["32","256","2048"],fontsize=8)
    fig.supylabel("Minimum detectable gain (points)",fontsize=9)
    fig.supxlabel("Labelled segments",fontsize=9)
    fig.legend([Line2D([],[],color=c,ls=s) for c,s in styles.values()],styles.keys(),
               loc="outside upper center",ncol=3,frameon=False,fontsize=8)
    save(fig,"audit_detectable_gain")


if __name__=="__main__":
    floors()
    data=np.load(SOURCE/"v2_case.npz")
    motivation(data)
    temporal()
    oracle_case(data)

