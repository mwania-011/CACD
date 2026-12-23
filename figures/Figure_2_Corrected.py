"""Reconstruct the author-approved reference Figure 2 as native vector art.

The positions of the confidence limits are illustrative, not experimental
observations. The L-shaped decision region is exact (tau_use = 0.20).
This script uses Matplotlib's bundled fonts, avoiding OS font fallbacks.
No CACD-PX method, protocol, or data are modified.

Run: python Figure_2_Corrected.py --outdir results/publication_figures
"""
import argparse
from pathlib import Path
import math
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties
from matplotlib.patches import Ellipse, FancyBboxPatch, FancyArrowPatch, Rectangle

# Coordinates are in the approved artwork's reference frame (not raster pixels).
RW, RH = 1493., 640.
W, H = 7.16, 7.16 * RH / RW
TAU = .20
FONTS = Path(matplotlib.get_data_path()) / "fonts" / "ttf"
REGULAR = FONTS / "DejaVuSans.ttf"
BOLD = FONTS / "DejaVuSans-Bold.ttf"

def build(outdir):
    outdir.mkdir(parents=True, exist_ok=True)
    assert REGULAR.is_file() and BOLD.is_file(), "Matplotlib bundled fonts missing"
    matplotlib.rcParams.update({
        "font.family": "DejaVu Sans",
        "mathtext.fontset": "stix",
        "pdf.fonttype": 42,
        "svg.fonttype": "none",
        "ps.fonttype": 42,
        "figure.dpi": 150,
        "savefig.facecolor":"white",
    })
    fig = plt.figure(figsize=(W,H), facecolor="white")
    ax = fig.add_axes([0,0,1,1])
    ax.set(xlim=(0,RW),ylim=(RH,0))
    ax.axis("off")
    black="#202529"; blue="#3e7598"; navy="#254963"; slate="#5f6b73"
    border="#aeb7bd"; shade="#eaf2f8"; grid="#dce1e5"
    # Font sizes are points at the final double-column publication width.
    bounds = []
    panels = []
    def tx(x,y,s,fs=6.0,ha="left",bold=False,color=black,fit=None,panel=None,**kw):
        artist = ax.text(x,y,s,fontsize=fs,ha=ha,va="center",color=color,
                    fontproperties=FontProperties(fname=str(BOLD if bold else REGULAR),size=fs),
                    **kw)
        if fit: bounds.append((artist,fit))
        if panel is not None: panels.append((artist,panel))
        return artist
    def ln(x0,y0,x1,y1,c=slate,lw=.65,ls="-",z=2):
        ax.plot([x0,x1],[y0,y1],color=c,lw=lw,ls=ls,zorder=z,
                solid_capstyle="round")
    def ar(x0,y0,x1,y1,c=slate,lw=.75,style="-|>",ms=5.6,z=5):
        ax.add_patch(FancyArrowPatch((x0,y0),(x1,y1),arrowstyle=style,
                    mutation_scale=ms,linewidth=lw,color=c,
                    shrinkA=0,shrinkB=0,zorder=z))
    def rect(x,y,w,h,fc,ec="none",lw=.6,z=1):
        ax.add_patch(Rectangle((x,y),w,h,facecolor=fc,edgecolor=ec,lw=lw,zorder=z))
    def box(x,y,w,h,first,second):
        ax.add_patch(FancyBboxPatch((x,y),w,h,boxstyle="round,pad=0,rounding_size=6",
                    fc="#f0f5f8",ec=slate,lw=.73,zorder=4))
        tx(x+w/2,y+h*.30,first,5.8,ha="center",fit=w-12,panel=0,zorder=5)
        tx(x+w/2,y+h*.72,second,6.1,ha="center",fit=w-12,panel=0,zorder=5)
    for x,s in [(249,"(a) Policy-defined evidence projection"),
                (746,"(b) Statistical certification"),
                (1244,"(c) Evidence-compatibility region")]:
        tx(x,53,s,7.2,ha="center",bold=True,fit=449,panel=int(x//497))
    ln(497,41,497,606,border,.55)
    ln(995,41,995,606,border,.55)

    # PANEL A: complete Boolean Hasse lattice of the three illustrative items.
    tx(249,100,r"Evidence-coalition lattice for $R=\{r_1,\ldots,r_K\}$",
       6.0,ha="center",fit=445,panel=0)
    pos={(1,2,3):(262,146),(1,2):(166,225),(1,3):(262,225),
         (2,3):(358,225),(1,):(166,318),(2,):(262,318),
         (3,):(358,318),():(262,398)}
    radii={(1,2,3):(27,11),(1,2):(36,21),(1,3):(31,13),
           (2,3):(31,13),(1,):(22,21),(2,):(22,21),
           (3,):(22,21),():(22,21)}
    def end(a,b):
        x,y=pos[a]; X,Y=pos[b]; rx,ry=radii[a]
        dx,dy=X-x,Y-y
        t=1/math.sqrt((dx/rx)**2+(dy/ry)**2)
        return x+t*dx,y+t*dy
    edges=[(a,b) for a in pos for b in pos
           if len(a)==len(b)+1 and set(b).issubset(a)]
    assert len(edges)==len(set(edges))==12
    for a,b in edges:
        if (a,b)==((1,2),(1,)):
            ar(*end(a,b),*end(b,a),navy,1.15,ms=8)
        else:
            ln(*end(a,b),*end(b,a),slate,.72)
    for node,(x,y) in pos.items():
        chosen=node in ((1,2),(1,))
        if chosen or len(node)<=1:
            rx,ry=radii[node]
            ax.add_patch(Ellipse((x,y),2*rx,2*ry,fc=shade if chosen else "white",
                         ec=navy if chosen else slate,
                         lw=1.0 if chosen else .75,zorder=4))
        lab=r"$\varnothing$" if not node else r"$\{"+",".join(map(str,node))+r"\}$"
        tx(x,y,lab,7.3,ha="center",color=navy if chosen else black,panel=0,zorder=6)

    candidate_desc=tx(42,188,"Candidate\ncoalition",5.8,linespacing=1.06,fit=86,panel=0)
    candidate_symbol=tx(124,225,r"$S_c=$",6.6,ha="right",color=navy,panel=0)
    tx(43,264,"Policy projection",5.7,bold=True,color=navy,fit=109,panel=0)
    tx(82,282,r"$\Pi_\chi(S_c,c)$",6.4,ha="center",fit=100,panel=0)
    tx(132,318,r"$S_a=$",6.6,ha="right",color=navy,panel=0)
    tx(35,348,"Authorized\nprojection",5.8,linespacing=1.0,fit=115,panel=0)

    # Reposition the policy equations beside (not underneath) the bottom of
    # the lattice, as in the reference. Each has a bounded text width.
    tx(335,358,r"$S_a=\Pi_\chi(S_c,c)\subseteq S_c$",6.3,fit=148,panel=0)
    tx(335,379,r"$A_{\mathrm{coal}}(S_a,c,\chi)=1$",6.3,fit=148,panel=0)
    tx(335,404,"No assumption of\npolicy monotonicity",5.5,linespacing=1.05,
       fit=148,panel=0)

    intervention_labels=[]
    for y,lab,r,phat,k,n in [
        (476,"Candidate\nintervention",r"$R_{S_c}$",r"\widehat p_c","k_c","n_c"),
        (549,"Authorized\nprojection",r"$R_{S_a}$",r"\widehat p_a","k_a","n_a")]:
        # A single centered three-line label: descriptor then its context.
        intervention_labels.append(tx(90,y,lab+"\n"+r,5.8,ha="center",
                                     linespacing=1.14,fit=112,panel=0))
        ar(153,y,174,y)
        box(178,y-22,78,44,"Model",r"$M_\theta$")
        ar(259,y,281,y)
        box(284,y-22,98,44,"Claim",r"Evaluator $E_c$")
        ar(385,y,411,y)
        tx(414,y,r"$"+phat+r"=\frac{"+k+"}{"+n+"}$",7.0,fit=70,panel=0)
    tx(249,597,r"Fixed query $q$, model $M_\theta$, decoding configuration, and claim evaluator $E_c$",
       5.5,ha="center",fit=454,panel=0)

    # PANEL B: comparable schematic probability axes.
    tx(746,100,r"Confidence allocation: $\delta=\alpha_c/2$",6.2,ha="center",fit=450,panel=1)
    x0,x1=542.,950.
    def px(v): return x0+(x1-x0)*v
    def rail(y,l,u,estimate):
        ln(x0,y,x1,y,slate,.82)
        for value in (0,.2,.4,.6,.8,1):
            x=px(value)
            ln(x,y-6,x,y+6,slate,.65)
            tx(x,y+19,f"{value:.1f}",5.8,ha="center",panel=1)
        yy=y-15
        rect(px(l),yy-5,px(u)-px(l),10,shade,z=3)
        ln(px(l),yy,px(u),yy,blue,1.15,z=4)
        for v in (l,u):
            ln(px(v),yy-7,px(v),yy+7,blue,.95,z=4)
        ax.plot(px(estimate),yy,"o",markersize=3.4,color=blue,zorder=5)

    tx(542,165,r"Candidate intervention: $R_{S_c}$",6.2,bold=True,fit=408,panel=1)
    rail(245,0,.515,.34)
    tx(px(.34),201,r"$\widehat p_c=\frac{k_c}{n_c}$",7.1,ha="center",panel=1)
    tx(758,190,"Candidate upper limit",6.0,bold=True,fit=193,panel=1)
    tx(758,209,r"$U_c=\mathrm{CP}_{\mathrm{upper}}(k_c,n_c;\delta)$",
       6.7,fit=193,panel=1)
    tx(542,335,r"Authorized projection: $R_{S_a}$",6.2,bold=True,color=navy,fit=408,panel=1)
    rail(415,.645,1,.80)
    tx(624,361,"Authorized lower limit",6.0,bold=True,fit=187,panel=1)
    tx(624,382,r"$L_a=\mathrm{CP}_{\mathrm{lower}}(k_a,n_a;\delta)$",
       6.7,fit=187,panel=1)
    tx(px(.80),372,r"$\widehat p_a=\frac{k_a}{n_a}$",7.1,ha="center",panel=1)
    ar(px(.645),455,px(1),455,slate,.8,style="<->",ms=5)
    for v in (.645,1):
        ln(px(v),447,px(v),463,slate,.55)
    tx((px(.645)+px(1))/2,474,r"$1-L_a$",7.3,ha="center",panel=1)
    tx(746,515,r"Population Fréchet upper bound: $Q=\min(p_c,1-p_a)$",
       6.3,ha="center",fit=438,panel=1)
    tx(746,546,r"Finite-sample CACD-PX certificate: $U_{\mathrm{PX}}=\min(U_c,1-L_a)$",
       6.3,ha="center",fit=438,panel=1)
    tx(746,587,r"$\Pr(D^+\leq Q\leq U_{\mathrm{PX}})\geq1-\alpha_c$",
       7.5,ha="center",fit=438,panel=1)

    # PANEL C: independently constructed exact region. No white label boxes
    # are used, so the boundary remains visually continuous.
    l,t,r,b=1100.,145.,1450.,550.
    y_ticks=[]
    def gx(v): return l+(r-l)*v
    def gy(v): return b-(b-t)*v
    rect(l,t,(r-l)*TAU,b-t,shade,z=1)
    rect(gx(TAU),gy(TAU),(r-l)*(1-TAU),(b-t)*TAU,shade,z=1)
    for v in (0,.2,.4,.6,.8,1):
        ln(gx(v),t,gx(v),b,grid,.55,z=2)
        ln(l,gy(v),r,gy(v),grid,.55,z=2)
        ln(gx(v),b,gx(v),b+6,slate,.62,z=3)
        ln(l-6,gy(v),l,gy(v),slate,.62,z=3)
        label="0.20" if v==TAU else f"{v:.1f}"
        tx(gx(v),b+19,label,5.8,ha="center",panel=2)
        y_ticks.append(tx(l-10,gy(v),label,5.8,ha="right",panel=2))
    ln(l,t,r,t,border,.55)
    ln(r,t,r,b,border,.55)
    ln(l,t,l,b,slate,.72)
    ln(l,b,r,b,slate,.72)
    ln(gx(TAU),t,gx(TAU),gy(TAU),navy,1.25,z=4)
    ln(gx(TAU),gy(TAU),r,gy(TAU),navy,1.25,z=4)
    ln(l,gy(TAU),gx(TAU),gy(TAU),slate,.6,"--",z=3)
    ln(gx(TAU),gy(TAU),gx(TAU),b,slate,.6,"--",z=3)
    cx=(gx(TAU)+r)/2
    # Bounded white backings mask only the faint grid, never the certification boundary.
    rect(gx(.24),194,r-gx(.24)-9,72,"white",z=2.6)
    rect(gx(.24),276,r-gx(.24)-9,43,"white",z=2.6)
    tx(cx,210,"Uncertified region",6.4,bold=True,ha="center",fit=270,panel=2)
    tx(cx,235,r"$\min(U_c,1-L_a)>\tau_{\mathrm{use}}$",6.6,ha="center",fit=270,panel=2)
    tx(cx,254,r"$\mathrm{EvidenceCompatible}=0$",6.6,ha="center",fit=270,panel=2)
    tx(cx,288,"Fixed certification threshold",5.8,ha="center",fit=270,panel=2)
    tx(cx,306,r"$\tau_{\mathrm{use}}=0.20$",6.6,ha="center",panel=2)
    tx(cx,497,r"Certified region: $\min(U_c,1-L_a)\leq\tau_{\mathrm{use}}$",
       6.0,ha="center",fit=278,panel=2,color=black)
    tx(cx,520,r"$\mathrm{EvidenceCompatible}=1$",6.6,ha="center",fit=278,panel=2)
    tx((l+r)/2,588,r"Candidate upper limit $U_c\in[0,1]$",6.2,ha="center",fit=435,panel=2)
    y_title=tx(1017,347,r"Authorized complement $1-L_a\in[0,1]$",6.2,ha="center",
       rotation=90,panel=2)

    # Fit text in reference-space allocated widths, independently of DPI
    # and installed system fonts. Clipping or silently crossing panel edges
    # is treated as an error.
    fig.canvas.draw()
    renderer=fig.canvas.get_renderer()
    scale=fig.bbox.width/RW
    for artist, available in bounds:
        extent=artist.get_window_extent(renderer)
        if extent.width > available*scale:
            artist.set_fontsize(artist.get_fontsize()*(available*scale/extent.width)*.985)
    fig.canvas.draw()
    renderer=fig.canvas.get_renderer()
    for artist,panel in panels:
        extent=artist.get_window_extent(renderer)
        xmin=extent.xmin/scale; xmax=extent.xmax/scale
        if xmin < panel*497-1 or xmax > min(RW,(panel+1)*497+1)+1:
            raise RuntimeError(f"Panel overflow: {artist.get_text()} [{xmin:.1f}, {xmax:.1f}]")
        if extent.ymin < 0 or extent.ymax > fig.bbox.height:
            raise RuntimeError(f"Vertical overflow: {artist.get_text()}")

    # Targeted collision checks for the three author-identified areas.
    # Convert the minimum intended reference-space gaps to display pixels.
    desc=candidate_desc.get_window_extent(renderer)
    sym=candidate_symbol.get_window_extent(renderer)
    assert desc.ymin >= sym.ymax+4*scale, "Candidate label overlaps its symbol"
    ylabel=y_title.get_window_extent(renderer)
    for tick in y_ticks:
        assert ylabel.xmax+7*scale <= tick.get_window_extent(renderer).xmin, "Vertical axis label overlaps tick"
    for label in intervention_labels:
        assert label.get_window_extent(renderer).xmax <= (153-7)*scale, "Intervention label overlaps input arrow"

    stem=outdir/"Figure_2_Corrected"
    fig.savefig(str(stem)+".pdf",metadata={"Title":"Projection-specific retrieval-dependence certification in CACD-PX"})
    fig.savefig(str(stem)+".svg")
    fig.savefig(str(stem)+".png",dpi=600)
    plt.close(fig)
    print(f"Saved {stem} PDF, SVG, PNG; {W:.2f} x {H:.3f} in; 600 dpi PNG; 12 Hasse edges.")

if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--outdir",type=Path,default=Path("."))
    build(parser.parse_args().outdir)
