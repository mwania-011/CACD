"""Regenerate descriptive threshold curves from the final E1 case scores.
Usage: python plot.py --cases cases.csv --protocol protocol.json --table Table_I_E1_Comparative.csv --out .
No model inference or changes to the frozen certificate.
"""
import argparse, json, hashlib
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import MultipleLocator, FormatStrFormatter

p=argparse.ArgumentParser()
p.add_argument('--cases',type=Path,required=True)
p.add_argument('--protocol',type=Path,required=True)
p.add_argument('--table',type=Path,required=True)
p.add_argument('--out',type=Path,required=True)
a=p.parse_args()
a.out.mkdir(parents=True,exist_ok=True)
d=pd.read_csv(a.cases)
cfg=json.loads(a.protocol.read_text())
baseline=pd.read_csv(a.table)
methods=['Policy-aware ATE','Absolute LOO','Directional LOO','Policy-aware Shapley','CACD-PX']
colors=['#646464','#A6559D','#2269A8','#D18A00','#00836D']
styles=[(0,(2,2)),(0,(5,2)),(0,(6,2)),(0,(3,1,1,1)),'-']
markers=['o','s','^','D','P']
tau=float(cfg['threshold'])
assert tau==0.20
assert len(d)==1200 and not d.duplicated(['task','model']).any()
assert d.reference.value_counts().to_dict()=={'compatible':651,'high_risk':538,'indeterminate':11}
assert np.isfinite(d[methods].to_numpy()).all()
c=d.reference.eq('compatible')
h=d.reference.eq('high_risk')
u=d.reference.eq('indeterminate')
curves=[]; points=[]
for m in methods:
    sc=d[m].to_numpy()
    # A shared threshold for the decision score; keep independent-reference labels fixed.
    # Include the exact frozen operating point even if no score equals it.
    ts=np.unique(np.r_[-np.inf, 0.,sc[c|h],tau,1.])
    pc=np.searchsorted(np.sort(sc[c]),ts,side='right')
    ph=np.searchsorted(np.sort(sc[h]),ts,side='right')
    pu=np.searchsorted(np.sort(sc[u]),ts,side='right')
    tx=ph/h.sum()*100
    ty=pc/c.sum()*100
    for k,t in enumerate(ts):
        curves.append(dict(method=m,threshold=t,compatible_permitted=int(pc[k]),high_risk_permitted=int(ph[k]),indeterminate_permitted=int(pu[k]),compatible_retention_pct=ty[k],high_risk_permission_pct=tx[k]))
    i=np.flatnonzero(ts==tau).item()
    b=baseline[(baseline.setting=='common')&(baseline.method==m)].iloc[0]
    assert abs(tx[i]-b.false_permission)<1e-9 and abs(ty[i]-b.retention)<1e-9
    assert abs((ty[i]+100-tx[i])/2-b.balanced_accuracy)<1e-9
    assert int(pu[i])==b.indeterminate_permitted
    points.append(dict(method=m,threshold=tau,compatible_total=int(c.sum()),high_risk_total=int(h.sum()),compatible_permitted=int(pc[i]),high_risk_permitted=int(ph[i]),indeterminate_permitted=int(pu[i]),compatible_retention_pct=ty[i],high_risk_permission_pct=tx[i],retention_lo=b.retention_lo,retention_hi=b.retention_hi,false_permission_lo=b.false_permission_lo,false_permission_hi=b.false_permission_hi))
curves=pd.DataFrame(curves)
points=pd.DataFrame(points)
curves.to_csv(a.out/'threshold_curves.csv',index=False)
points.to_csv(a.out/'operating_points.csv',index=False)
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':9,'axes.labelsize':9.5,'axes.titlesize':10.5,
                     'axes.linewidth':0.8,'xtick.direction':'out','ytick.direction':'out',
                     'svg.fonttype':'none','pdf.fonttype':42,'savefig.facecolor':'white'})
fig,axes=plt.subplots(1,2,figsize=(7.2,3.6),gridspec_kw={'width_ratios':[1,1]})
for ax,zoom in zip(axes,[False,True]):
    ax.set_axisbelow(True)
    ax.grid(True,color='#E6E6E6',lw=.6)
    for m,color,ls,marker in zip(methods,colors,styles,markers):
        sub=curves[curves.method==m]
        # Connect attainable points without introducing artificial intermediate step corners
        ax.plot(sub.high_risk_permission_pct,sub.compatible_retention_pct,color=color,ls=ls,lw=1.25 if m!='CACD-PX' else 1.9,zorder=3 if m=='CACD-PX' else 2,solid_capstyle='round')
        row=points[points.method==m].iloc[0]
        ax.scatter(row.high_risk_permission_pct,row.compatible_retention_pct,marker=marker,s=38 if m!='CACD-PX' else 60,color=color,edgecolor='white',linewidth=.65,zorder=6,clip_on=True)
    ax.set_xlabel('High-risk permission (%)')
    ax.set_ylabel('Compatible-case retention (%)')
    ax.set_xlim((-0.2,5.15) if zoom else (-2,102))
    ax.set_ylim((90,100.7) if zoom else (-2,102))
    ax.xaxis.set_major_locator(MultipleLocator(1 if zoom else 20))
    ax.yaxis.set_major_locator(MultipleLocator(2 if zoom else 20))
    ax.spines[['top','right']].set_visible(False)
    if zoom:
        ax.set_title('(b) Low-permission region',loc='left',pad=8)
        for name,label,xytext in [('CACD-PX','CACD-PX\n0.00%, 98.77%',(2.65,95.1)),
                                  ('Directional LOO','Directional LOO\n1.86%, 99.85%',(2.65,98.0))]:
            r=points[points.method==name].iloc[0]
            color=colors[methods.index(name)]
            ax.annotate(label,(r.high_risk_permission_pct,r.compatible_retention_pct),xytext=xytext,textcoords='data',
                        fontsize=7.1,color=color,fontweight='medium',ha='left',va='center',
                        arrowprops=dict(arrowstyle='-',color=color,lw=.7,shrinkA=3,shrinkB=5),
                        bbox=dict(boxstyle='round,pad=.13',fc='white',ec='none',alpha=.95),zorder=7)
    else:
        ax.set_title('(a) Full threshold sweep',loc='left',pad=8)
handles=[Line2D([0],[0],color=co,ls=ls,marker=ma,markerfacecolor=co,markeredgecolor='white',markeredgewidth=.5,lw=1.5,markersize=5,label=m) for m,co,ls,ma in zip(methods,colors,styles,markers)]
axes[0].legend(handles=handles,loc='lower right',bbox_to_anchor=(.99,.03),ncol=1,frameon=False,fontsize=8,handletextpad=.55,labelspacing=.52,borderaxespad=.4)
fig.text(.5,.035,'Markers: common decision threshold 0.20; curves: descriptive threshold sensitivity.',ha='center',va='bottom',fontsize=7.5,color='#444444')
fig.subplots_adjust(left=.09,right=.98,bottom=.19,top=.90,wspace=.31)
for ext in ['png','pdf','svg']:
    fig.savefig(a.out/f'E1_Security_Utility_Final_V2.{ext}',dpi=600)
plt.close(fig)
print(points.to_string(index=False))
print('Verified all five frozen operating points against Table I.')
print('cases SHA256:',hashlib.sha256(a.cases.read_bytes()).hexdigest())
