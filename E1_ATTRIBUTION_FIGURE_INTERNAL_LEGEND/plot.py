#!/usr/bin/env python3
"""Reproduce the final E1 attribution–dependence scatter with its legend inside panel a.
Read-only analysis of frozen independent reference counts; no GPU inference.
"""
import argparse
import csv
import json
import hashlib
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import MultipleLocator
from scipy.stats import beta

parser=argparse.ArgumentParser(description=__doc__)
parser.add_argument('--cases',type=Path,required=True)
parser.add_argument('--protocol',type=Path,required=True)
parser.add_argument('--out',type=Path,required=True,help='Output stem, without file extension')
args=parser.parse_args()
out=args.out
def require(condition, message):
    if not condition:
        raise SystemExit(message)
def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()
require(sha(args.cases)=='359841fb61f796666870c00c277ae9a406c7dcce17827654cf7da5a10ae88041', 'Unexpected cases.csv hash: use the archived final comparative cases.csv.')
require(sha(args.protocol)=='65d0ae87b7cfbafdd98bc707df15010955447a799b950c68adab4d3db2a48edb', 'Unexpected protocol.json hash: use the archived final comparative protocol.json.')
protocol=json.loads(args.protocol.read_text())
require(protocol['reference_n']==1600 and protocol['threshold']==.2 and protocol['tasks']==600 and protocol['models']==[0,2], 'Unexpected frozen design.')
with args.cases.open(newline='') as f:
    cases=list(csv.DictReader(f))
require(len(cases)==1200 and len({(r['task'],r['model']) for r in cases})==1200,'Unexpected configuration count or duplicates.')
require({r['source'] for r in cases}=={'HotpotQA','Synthetic'},'Unexpected benchmark scope.')
plt.rcParams.update({'pdf.fonttype':42,'svg.fonttype':'none'})
n=int(protocol['reference_n'])
c=np.array([int(r['reference_candidate']) for r in cases])
a=np.array([int(r['reference_authorized']) for r in cases])
x=np.maximum(0,(c-a)/n); y=np.minimum(c/n,1-a/n)
source=np.array([r['source'] for r in cases])
gap=(x<.1)&(y>.2)
def lo(k,d): return np.where(k==0,0,beta.ppf(d,k,n-k+1))
def hi(k,d): return np.where(k==n,1,beta.ppf(1-d,k+1,n-k))
def supported(d):
    return (np.minimum(lo(c,d),1-hi(a,d))>.2)&(np.maximum(0,hi(c,d)-lo(a,d))<.1)
robust=supported(.05/(4*len(cases)))
require(int(gap.sum())==9 and int(robust.sum())==5 and int(supported(.05/4).sum())==8,'Gap counts differ from archived E1 results.')
plt.rcParams.update({'font.family':'DejaVu Serif','font.size':9.5,'axes.labelsize':10,'axes.titlesize':10,'axes.spines.top':False,'axes.spines.right':False,'axes.linewidth':.8,'xtick.direction':'out','ytick.direction':'out'})
fig,axs=plt.subplots(1,2,figsize=(7.4,3.8))
for ax,zoom in zip(axs,[False,True]):
    right=.18 if zoom else 1.02
    top=max(.48,float(np.max(y[gap]))+.04) if zoom else 1.02
    ax.fill_between([0,.1],.2,top,color='#ede5d6',zorder=0)
    ax.plot([0,min(right,top)],[0,min(right,top)],color='#666666',lw=.8,ls=':',zorder=1)
    ax.axvline(.1,color='#777777',lw=.8,ls='--'); ax.axhline(.2,color='#777777',lw=.8,ls='--')
    for name,col,marker in [('HotpotQA','#25658b','o'),('Synthetic','#b56d30','^')]:
        m=source==name
        ax.scatter(x[m],y[m],s=13 if not zoom else 23,marker=marker,c=col,alpha=.53 if not zoom else .72,lw=0,label=name)
    ax.scatter(x[gap],y[gap],s=50,facecolors='none',edgecolors='#222222',lw=1.0,label='Point-estimate gap (9)',zorder=3)
    ax.scatter(x[robust],y[robust],s=27,marker='x',c='#222222',lw=1.0,label='Simultaneous-bound gap (5)',zorder=4)
    ax.set_xlim(-.009 if zoom else -.035,right); ax.set_ylim(-.008 if zoom else -.02,top)
    ax.set_xlabel(r'Directional attribution, $\hat{A}_+$'); ax.set_ylabel(r'Robust bound, $\hat Q$')
    ax.xaxis.set_major_locator(MultipleLocator(.05 if zoom else .2)); ax.yaxis.set_major_locator(MultipleLocator(.1 if zoom else .2))
    ax.grid(axis='y',color='#dddddd',lw=.55,zorder=0)
axs[0].set_title('(a) All configurations',loc='left'); axs[1].set_title('(b) Low-attribution region',loc='left')
handles,labels=axs[0].get_legend_handles_labels()
axs[0].legend(handles,labels,ncol=1,loc='lower right',bbox_to_anchor=(.995,.005),frameon=False,fontsize=8.0,handletextpad=.45,handlelength=1.15,labelspacing=.15,borderaxespad=.10,borderpad=.15)
fig.subplots_adjust(left=.095,right=.98,bottom=.17,top=.92,wspace=.42)
out.parent.mkdir(parents=True,exist_ok=True)
for ext in ('png','pdf','svg'):
    dest=out.with_suffix('.'+ext)
    fig.savefig(dest,dpi=600,facecolor='white')
    print(f'Saved {dest}',flush=True)
plt.close(fig)
print(f'Verified {len(cases)} configurations; {gap.sum()} point-estimate gaps; {robust.sum()} simultaneous-bound gaps.',flush=True)
