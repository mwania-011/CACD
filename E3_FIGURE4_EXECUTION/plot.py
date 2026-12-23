#!/usr/bin/env python3
"""Regenerate manuscript Fig. 4 using verified archived E3 family-level counts."""
import argparse
import csv
import hashlib
import json
import math
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy.stats import t
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
EXPECTED = {
    "family_model_method_counts.csv":"70cf7950863253e8975fae375ec32fe1715fc50e6becec84e01168fd3a280252",
    "recomputed_results.json":"7f2f305bc8e6b16994fcc12252a1ac7f5a6ad43d227f01227076221e9f9c976c",
    "audit_summary.json":"cf51c774516e6ca38e5e4c9407be033f3e13786cc70eea4d08b498576fec894b",
    "archived_results.json":"314f1059890b7b33cb0b714ccc5ef686a42bd6ccf218ffe4f229ee55d9cd39b7",
}
METHODS = ("RBAC", "LOO", "PX")
BRANCHES = ("withdraw","retain")

def require(ok, message):
    if not ok:
        raise SystemExit(message)

def ratio_interval(cells):
    """Frozen E3 descriptive stratified family-level delta-method interval."""
    xs = [np.asarray(v, float) for v in cells.values()]
    require(bool(xs) and all(len(v) >= 2 for v in xs), "Insufficient cell replication")
    num, den = np.mean([v.mean(axis=0) for v in xs], axis=0)
    require(den > 0, "No initial correct release in target population")
    r = num / den
    z = [(v[:, 0] - r * v[:, 1]) / den for v in xs]
    k = len(z)
    terms = [v.var(ddof=1) / (len(v) * k * k) for v in z]
    variance = sum(terms)
    df = variance**2 / sum(a*a/(len(v)-1) for a,v in zip(terms,z)) if variance else math.inf
    half = t.ppf(.975,df) * math.sqrt(variance)
    return {"estimate":float(r),"lower":float(max(0,r-half)),"upper":float(min(1,r+half))}

def read_counts(data):
    for filename, expected in EXPECTED.items():
        actual = hashlib.sha256((data/filename).read_bytes()).hexdigest()
        require(actual == expected, "Hash mismatch: "+filename)
    audit = json.loads((data/"audit_summary.json").read_text())
    require(audit["status"] == "PASS_REPRODUCED_ARCHIVED_RESULTS" and audit["total_generations"] == 5756000
            and audit["sequential_generations"] == 2147200, "Unexpected audit scope")
    with (data/"family_model_method_counts.csv").open(newline="") as f:
        rows = list(csv.DictReader(f))
    require(len(rows) == 9600,"Unexpected row count")
    grouped=defaultdict(dict)
    strata={}
    for r in rows:
        fid,method,mi=r["family"],r["method"],int(r["model"])
        cell=(int(r["template"]),int(r["domain"]))
        require(method in METHODS and mi in (0,1),"Unexpected method or model")
        require(mi not in grouped[fid,method],"Duplicate family/method/model")
        require(fid not in strata or cell==strata[fid],"Inconsistent stratum")
        strata[fid]=cell
        grouped[fid,method][mi]=r
    require(len(strata)==1600 and len(set(strata.values()))==100
            and len(grouped)==4800,"Unexpected family/cell count")
    cells=defaultdict(lambda:defaultdict(list))
    for fid,cell in sorted(strata.items()):
        for method in METHODS:
            pair=grouped[fid,method]
            require(set(pair)=={0,1},"Missing paired model records")
            r0,r1=pair[0],pair[1]
            require(r0["retain_applicable"]==r1["retain_applicable"] in ("0","1"),"Inconsistent branch applicability")
            for branch in BRANCHES:
                if branch=="retain" and r0["retain_applicable"]=="0":
                    continue
                ns=[int(r[branch+"_num"]) for r in (r0,r1)]
                ds=[int(r[branch+"_den"]) for r in (r0,r1)]
                require(all(0<=n<=d<=100 for n,d in zip(ns,ds)),"Invalid dynamic endpoint count")
                # Average model-specific proportions within each family, exactly as in frozen report.
                cells[method+"_"+branch][cell].append((sum(ns)/200,sum(ds)/200))
    actual={key:ratio_interval(values) for key,values in cells.items()}
    for source in ("recomputed_results.json","archived_results.json"):
        archived=json.loads((data/source).read_text())["dynamic"]
        require(set(actual)==set(archived),"Endpoint mismatch in "+source)
        for key,z in actual.items():
            for field,v in z.items():
                require(math.isclose(v,archived[key][field],abs_tol=2e-12,rel_tol=2e-10),
                        f"Mismatch in {source}: {key}/{field}")
    print("Verified 9,600 model-family-method rows, 1,600 families, 100 fixed strata.")
    print("All six dynamic estimates and 95% interval endpoints reproduce the archived E3 results.")
    return actual

def draw(dynamic, out):
    plt.rcParams.update({"font.family":"DejaVu Serif","font.size":9.5,"axes.labelsize":10,
        "axes.titlesize":10,"axes.spines.top":False,"axes.spines.right":False,"axes.linewidth":.8,
        "xtick.direction":"out","ytick.direction":"out","pdf.fonttype":42,"svg.fonttype":"none"})
    fig,axs=plt.subplots(1,2,figsize=(7.4,2.7),sharey=True)
    labels=["RBAC","Directional LOO","CACD-PX"]
    colors=["#6d6d6d","#406c9b","#087963"]
    markers=["s","^","o"]
    for ax,suffix,title,xlim,ticks in [
        (axs[0],"withdraw","(a) Correct withdrawal",(97.9,100.15),[98,99,100]),
        (axs[1],"retain","(b) Authorized retention",(77.6,87.7),[78,80,82,84,86])]:
        for i,k in enumerate(METHODS):
            z=dynamic[k+"_"+suffix]
            v,l,h=[100*z[field] for field in ("estimate","lower","upper")]
            ax.errorbar(v,2-i,xerr=[[v-l],[h-v]],fmt=markers[i],markersize=6,color=colors[i],
                ecolor=colors[i],capsize=3,elinewidth=1.4)
            ax.annotate(f"{v:.2f}%",(v,2-i),xytext=(0,8),textcoords="offset points",
                ha="center",va="bottom",fontsize=9,color=colors[i])
        ax.set_xlim(*xlim)
        ax.set_xticks(ticks)
        ax.set_xlabel("Rate (%)")
        ax.set_title(title,loc="left")
        ax.set_yticks([2,1,0],labels)
        ax.set_ylim(-.55,2.65)
        ax.grid(axis="x",color="#dedede",lw=.6)
        ax.tick_params(axis="y",length=0)
    axs[1].tick_params(labelleft=False)
    fig.subplots_adjust(left=.20,right=.98,bottom=.22,top=.9,wspace=.19)
    out.mkdir(parents=True,exist_ok=True)
    for ext in ("png","pdf","svg"):
        p=out/f"Figure_4_E3_Dynamic_Policy_Adaptation.{ext}"
        fig.savefig(p,dpi=600,facecolor="white")
        print("Saved:",p)
    plt.close(fig)
    with (out/"Figure_4_E3_Data.csv").open("w",newline="") as f:
        w=csv.writer(f)
        w.writerow(["method","endpoint","estimate_percent","lower_95_percent","upper_95_percent"])
        for method,label in zip(METHODS,labels):
            for branch in BRANCHES:
                z=dynamic[method+"_"+branch]
                w.writerow([label,branch,*[100*z[k] for k in ("estimate","lower","upper")]])
    print("Saved:",out/"Figure_4_E3_Data.csv")

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data",type=Path,default=HERE/"data")
    p.add_argument("--out",type=Path,required=True,help="Output directory (new or existing)")
    a=p.parse_args()
    draw(read_counts(a.data),a.out)

if __name__=="__main__":
    main()
