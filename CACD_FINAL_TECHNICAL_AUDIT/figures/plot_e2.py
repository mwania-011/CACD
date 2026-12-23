# Reproduce the manuscript E2 Fig. 3 from archived results; no new E2 experiment.
from pathlib import Path
import argparse,csv,json
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
p=argparse.ArgumentParser();p.add_argument('--out',required=True,type=Path);a=p.parse_args()
out=a.out;E2=Path(__file__).resolve().parent.parent/'e2'
def readcsv(p):
    with p.open(newline='') as f: return list(csv.DictReader(f))
matched=json.loads((E2/'e2_matched_scope_verification.json').read_text())
if matched['CACD-PX']!=matched['Exact CP']:raise ValueError('Matched exact-CP discrepancy')
plt.rcParams.update({'font.family':'DejaVu Serif','font.size':9.5,'axes.labelsize':10,'axes.titlesize':10,'axes.spines.top':False,'axes.spines.right':False,'axes.linewidth':.8,'xtick.direction':'out','ytick.direction':'out','pdf.fonttype':42,'svg.fonttype':'none'})
curve=readcsv(E2/'certificate_convergence.csv')
fig,axs=plt.subplots(1,2,figsize=(7.4,3.35),sharey=True)
colors=['#276b9d','#b78618','#aa5426','#087963'];marks=['o','s','^','D'];ls=['--','-.',':','-']
mnames=['CACD-Hoeffding','CACD-Empirical Bernstein','CACD-Clopper-Pearson','CACD-PX']
mn=['Hoeffding','Empirical Bernstein','Exact CP','CACD-PX']
ns=[50,100,200,400,800,1600]
for i,(m,key) in enumerate(zip(mnames,mn)):
    a0=[float(next(r['mean_excess'] for r in curve if r['method']==m and int(r['n'])==n)) for n in ns]
    axs[0].plot(ns,a0,marker=marks[i],color=colors[i],ls=ls[i],lw=1.5,ms=4,label=mn[i])
    for_panel=key in ['Hoeffding','Empirical Bernstein','CACD-PX']
    if for_panel:
        ns2=[50,100,200,300,400,800,1600]
        axs[1].plot(ns2,[matched[key][str(n)]['mean_excess'] for n in ns2],marker=marks[i],color=colors[i],ls=ls[i],lw=1.5,ms=4,label=key if key!='CACD-PX' else 'CACD-PX = exact CP')
for ax,t in zip(axs,['(a) Original confidence allocation','(b) Matched fixed-projection allocation']):
    ax.set_title(t,loc='left',fontsize=9.3)
    ax.set_xscale('log',base=2);ax.set_xticks(ns,[str(n) for n in ns]);ax.tick_params(axis='x',labelsize=8.4)
    ax.set_xlabel('Samples per intervention',fontsize=9);ax.axhline(.05,color='0.50',lw=.9,ls='--')
    ax.grid(axis='y',color='0.88',lw=.6);ax.set_ylim(0,.4)
axs[0].set_ylabel('Mean certificate excess')
axs[0].legend(loc='upper right',fontsize=7.7,frameon=False)
axs[1].legend(loc='upper right',fontsize=7.7,frameon=False)
fig.subplots_adjust(left=.10,right=.98,bottom=.20,top=.88,wspace=.14)
out.mkdir(parents=True,exist_ok=True)
for ext in ('png','pdf','svg'):
    fig.savefig(out/f'Figure_3_E2_Certificate_Excess.{ext}',dpi=600,facecolor='white')
plt.close(fig)

