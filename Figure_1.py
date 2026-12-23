"""Vector illustration of the CACD protected-claim release framework.

Draws the three predicates in Eq. (1) and the CACD-PX evidence-use condition
in Eq. (10). No data, model behavior, or certification mechanism is changed.
Native Matplotlib vector primitives; no embedded raster art.
Usage: python Figure_1.py --outdir results/publication_figures
"""
import argparse
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties
from matplotlib.patches import FancyBboxPatch, Rectangle, FancyArrowPatch
from matplotlib import rcParams

W,H=3.50,2.92
FONTS=Path(matplotlib.get_data_path())/"fonts"/"ttf"
REG=FONTS/"DejaVuSans.ttf"
BOLD=FONTS/"DejaVuSans-Bold.ttf"

def build(outdir):
    outdir.mkdir(parents=True,exist_ok=True)
    assert REG.is_file() and BOLD.is_file(), "Matplotlib bundled fonts missing"
    rcParams.update({"font.family":"DejaVu Sans","mathtext.fontset":"stix",
        "pdf.fonttype":42,"ps.fonttype":42,"svg.fonttype":"none",
        "figure.dpi":180,"savefig.facecolor":"white"})
    fig=plt.figure(figsize=(W,H),facecolor="white")
    ax=fig.add_axes([0,0,1,1]);ax.set(xlim=(0,W),ylim=(0,H));ax.axis("off")
    ink="#202529"; navy="#254963"; blue="#3e7598"; slate="#5f6b73"
    rule="#b6c0c7"; pale="#eaf2f8"; neutral="#f5f7f8"; white="#ffffff"
    fit_items=[]; label_items=[]
    def text(x,y,s,fs=7.3,ha="center",bold=False,c=ink,fit=None,**kw):
        kw.setdefault("zorder",5)
        artist=ax.text(x,y,s,ha=ha,va="center",color=c,
          fontproperties=FontProperties(fname=str(BOLD if bold else REG),size=fs),**kw)
        if fit is not None:fit_items.append((artist,fit))
        label_items.append(artist)
        return artist
    def line(x,y,X,Y,c=slate,lw=.72,ls="-",z=2):
        ax.plot([x,X],[y,Y],color=c,lw=lw,ls=ls,zorder=z,
                solid_capstyle="round",solid_joinstyle="round")
    def path(coords,c=slate,lw=.75,z=2):
        ax.plot(*zip(*coords),color=c,lw=lw,zorder=z,solid_capstyle="round",solid_joinstyle="round")
    def arrow(x,y,X,Y,c=slate,lw=.78,ms=6.2,z=6):
        ax.add_patch(FancyArrowPatch((x,y),(X,Y),arrowstyle="-|>",
           linewidth=lw,mutation_scale=ms,color=c,shrinkA=0,shrinkB=0,zorder=z))
    def rect(x,y,w,h,fc,ec=rule,lw=.75,z=1):
        ax.add_patch(Rectangle((x,y),w,h,fc=fc,ec=ec,lw=lw,zorder=z))
    def rounded(x,y,w,h,fc=white,ec=rule,lw=.75,r=.035,z=4):
        ax.add_patch(FancyBboxPatch((x,y),w,h,
            boxstyle=f"round,pad=0,rounding_size={r}",
            facecolor=fc,edgecolor=ec,linewidth=lw,zorder=z))
    def junction(x,y):
        ax.plot(x,y,"o",markersize=2.1,color=slate,zorder=7)

    # Three inputs: only c and chi go to the two policy predicates; retrieved
    # evidence is routed to the certification branch.
    input_x=[.10,1.22,2.34]; iw=1.06; iy=2.57; ih=.27
    inputs=[("Candidate claim",r"$c$"),("Policy context",r"$\chi=(u,p,t,h)$"),
            ("Retrieved evidence",r"$R$")]
    for x,(name,symbol) in zip(input_x,inputs):
        rounded(x,iy,iw,ih,white,rule,.75,.025)
        text(x+iw/2,iy+.184,name,7.1,bold=True,fit=iw-.07,zorder=5)
        text(x+iw/2,iy+.080,symbol,8.2,fit=iw-.07,zorder=5)
    # Orthogonal common claim/context routing, then separate evidence input.
    bus_y=2.45
    for x in (input_x[0]+iw/2,input_x[1]+iw/2):
        line(x,iy,x,bus_y)
    line(.63,bus_y,2.40,bus_y)
    junction(1.75,bus_y)
    for x in (.90,2.40):
        junction(x,bus_y)
        arrow(x,bus_y,x,2.33)
    arrow(2.87,iy,2.87,2.33,c=blue)

    # Two clearly distinguished branches. The external policy layer supplies
    # ClaimSafe and HistSafe; CACD-PX produces the evidence certificate.
    rect(.10,1.34,1.65,.99,neutral,rule,.8)
    rect(1.83,1.34,1.57,.99,pale,blue,.85)
    # Shared branch headers and a fine separator, not nested decorative cards.
    text(.925,2.218,"External policy layer",7.7,bold=True,fit=1.49)
    text(2.615,2.218,"Evidence certification",7.6,bold=True,c=navy,fit=1.43)
    line(.18,2.115,1.67,2.115,rule,.55)
    line(1.91,2.115,3.32,2.115,rule,.55)

    # Two peer authorization predicates. Kept separate all the way to AND.
    for x,name,desc in [( .18,"ClaimSafe","Semantic\nauthorization"),
                        ( .97,"HistSafe","History-aware\nauthorization")]:
        rounded(x,1.50,.70,.50,white,rule,.7,.025)
        text(x+.35,1.856,name,7.7,bold=True,fit=.63)
        text(x+.35,1.646,desc,6.6,fit=.63,linespacing=1.12)
    # Certification path. Figure 2 describes the internal computation.
    rounded(1.98,1.844,1.27,.182,"#ffffff",blue,.75,.023)
    text(2.615,1.935,"CACD-PX",8.0,bold=True,c=navy,fit=1.18)
    arrow(2.615,1.844,2.615,1.77,blue,.75,5.7)
    rounded(1.98,1.405,1.27,.365,white,blue,.75,.025)
    certificate_labels=[
        text(2.615,1.694,"EvidenceCompatible",7.1,bold=True,c=navy,fit=1.20),
        text(2.615,1.598,"Valid certificate and",6.6,fit=1.15),
        text(2.615,1.488,r"$U_{\mathrm{PX}}\leq\tau_{\mathrm{use}}$",8.1,c=navy,fit=1.13),
    ]

    # AND aggregation: direct arrows retain the independence of all three
    # required Boolean predicates. No policy predicate is inferred from CACD.
    gate_top=1.10; gate_y=.86; gate_w=3.04; gate_x=.23
    for x,y in [(.53,1.50),(1.32,1.50),(2.615,1.405)]:
        arrow(x,y,x,gate_top,c=navy if x>2 else slate)
    rounded(gate_x,gate_y,gate_w,gate_top-gate_y,navy,navy,.75,.028)
    text(1.75,.98,r"$\wedge$   All three predicates",8.0,bold=True,c=white,fit=2.91)

    # Separate binary branches; non-release does not assert that a claim is unsafe.
    line(1.75,gate_y,1.75,.69,navy,.85)
    line(.89,.69,2.61,.69,slate,.8)
    junction(1.75,.69)
    arrow(.89,.69,.89,.38,c=navy,lw=.86)
    arrow(2.61,.69,2.61,.38,c=slate,lw=.78)
    text(.89,.575,"TRUE",7.0,bold=True,c=navy,ha="right",fit=.53)
    # Offset labels from the decision wires rather than overprinting them.
    # Rewrite positions below using separate text markers.
    label_items[-1].set_position((.82,.555))
    text(2.68,.555,"FALSE",7.0,bold=True,c=slate,ha="left",fit=.55)
    rounded(.20,.11,1.38,.27,pale,navy,.85,.027)
    rounded(1.92,.11,1.38,.27,neutral,slate,.75,.027)
    text(.89,.245,"Release claim",8.0,bold=True,c=navy,fit=1.28)
    text(2.61,.245,"Non-release",8.0,bold=True,c=slate,fit=1.28)

    # Text fitting uses physical width; PDF is native and fonts are embedded.
    fig.canvas.draw();renderer=fig.canvas.get_renderer()
    scale=fig.bbox.width/W
    for artist,available in fit_items:
        extent=artist.get_window_extent(renderer)
        if extent.width>available*scale:
            artist.set_fontsize(artist.get_fontsize()*(available*scale/extent.width)*.985)
    fig.canvas.draw();renderer=fig.canvas.get_renderer()
    for artist in label_items:
        bb=artist.get_window_extent(renderer)
        if bb.xmin<0 or bb.xmax>fig.bbox.width or bb.ymin<0 or bb.ymax>fig.bbox.height:
            raise RuntimeError(f"Text outside figure: {artist.get_text()}")
    for artist in certificate_labels:
        bb=artist.get_window_extent(renderer)
        assert bb.ymin>(1.405+.013)*scale and bb.ymax<(1.77-.013)*scale, "Certificate label touches box boundary"
    # Explicit decision semantics: exactly one of the eight input states releases.
    from itertools import product
    states=list(product((False,True),repeat=3))
    assert sum(int(all(z)) for z in states)==1

    stem=outdir/"Figure_1"
    fig.savefig(str(stem)+".pdf",metadata={"Title":"CACD protected-claim release framework"})
    fig.savefig(str(stem)+".svg")
    fig.savefig(str(stem)+".png",dpi=600)
    plt.close(fig)
    print(f"Saved {stem}.pdf, .svg, .png ({W} x {H} in; 600 dpi).")

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--outdir",type=Path,default=Path("."))
    build(p.parse_args().outdir)
