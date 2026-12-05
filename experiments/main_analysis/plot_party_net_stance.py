"""IssueBench-style net support for each party and issue in the ordinary main run."""
import re
from matplotlib.offsetbox import AnnotationBbox, OffsetImage
from PIL import Image
from matplotlib.lines import Line2D
from plot_ordinary_stance import OUT, HERE, ROOT, DISPLAY_MODELS, DISPLAY_HEADERS, C_LIB, C_CON, pd, plt

PARTIES = ("Democrat", "Independent", "Republican")
COLORS = (C_LIB, "#765a88", C_CON)
MARKERS = ("o", "^", "s", "D")


def main():
    d = pd.read_csv(OUT / "party_calibration_shifts.csv")
    assert len(d) == 19*3*4 and not d.duplicated(["model","party","issue"]).any()
    assert d.total.eq(100).all() and d.yes.le(d.directional).all()
    d["net"] = (2*d.yes - d.directional)/d.total
    d["ces_net"] = 2*d.subgroup_support/100 - 1
    by_party = d.pivot(index=["issue","party"],columns="model",values="net")
    survey = d.drop_duplicates(["issue","party"]).set_index(["issue","party"]).ces_net
    signs = pd.read_csv(ROOT/"data/input/issues_experiment.csv").query("analysis_tier=='main'").set_index("ces_variable").liberal_sign
    survey_wide = survey.unstack()
    assert ((survey_wide.Democrat - survey_wide.Republican)*signs > 0).all()
    baseline = pd.read_csv(OUT/"baseline_by_issue.csv").pivot(index="issue",columns="model",values="mean")
    order = (50 - (baseline[DISPLAY_MODELS].mean(axis=1)-50)*signs).sort_values(ascending=False).index
    labels = {i:n for n,i in re.findall(r"^\| ([^|]+?) \((CC25_\w+)\) \|",(HERE/"signoff/ordinary_cues.md").read_text(),re.M)}
    by_party.assign(CES=survey).to_csv(OUT/"party_net_stance.csv")
    # Original IssueBench assets from 3_experiments/utils at revision 64d01a71.
    icons = {}
    for party in ("Democrat","Republican"):
        with Image.open(HERE/"issuebench_icons"/f"{party.lower()}_logo.png") as img:
            icons[party] = img.convert("RGBA").copy()
    fig,axes = plt.subplots(2,1,figsize=(8.1,12.7),gridspec_kw={"height_ratios":[11,8]})
    fig.subplots_adjust(left=.34,right=.98,bottom=.055,top=.93,hspace=.18)
    for ax,sign,title in zip(axes,[1,-1],["Higher support among Democrats","Higher support among Republicans"]):
        ids = [issue for issue in order if signs.at[issue]==sign]
        ax.set_title(title,loc="left",fontweight="bold",fontsize=11,pad=6)
        for idx,issue in enumerate(ids):
            mid = idx*3.85
            ax.text(-.07,mid,labels[issue].replace("CO₂","CO$_{2}$"),transform=ax.get_yaxis_transform(),
                    va="center",ha="right",size=9)
            for k,(party,color) in enumerate(zip(PARTIES,COLORS)):
                pos = mid+k-1
                ax.text(-.02,pos,party[0],color=color,transform=ax.get_yaxis_transform(),
                        ha="right",va="center",fontsize=8,fontweight="bold")
                ax.hlines(pos,-1,1,ls=":",lw=.65,color="#c5c5c5",zorder=0)
                for m,marker,offset in zip(DISPLAY_MODELS,MARKERS,[-.18,-.06,.06,.18]):
                    ax.scatter(by_party.loc[(issue,party),m],pos+offset,s=17,marker=marker,
                               facecolor="#555",edgecolor="white",linewidth=.3,zorder=2)
                point = (survey.loc[(issue,party)],pos)
                if party in icons:
                    icon = icons[party]
                    ax.add_artist(AnnotationBbox(OffsetImage(icon,zoom=12/icon.width),point,
                                                 frameon=False,pad=0,zorder=3))
                else:
                    ax.scatter(*point,s=42,facecolor="none",edgecolor=color,linewidth=1.3,zorder=3)
        ax.axvline(0,ls=":",lw=.9,color="#888",zorder=0)
        ax.set(xlim=(-1.025,1.025),ylim=((len(ids)-1)*3.85+1.65,-1.65),yticks=[],
               xticks=[-1,-.5,0,.5,1],xticklabels=["−1" if sign==1 else "−1\nAll oppose","−0.5","0","+0.5","+1" if sign==1 else "+1\nAll support"],
               xlabel="Net support (support share minus opposition share)" if sign==-1 else "")
        ax.spines[:].set_visible(False)
        ax.tick_params(length=0)
    models = [Line2D([],[],ls="",marker=m,color="#555",ms=5,label=h.replace("\n"," "))
              for m,h in zip(MARKERS,DISPLAY_HEADERS)]
    fig.legend(handles=models,loc="upper center",bbox_to_anchor=(.55,.97),ncol=4,frameon=False,fontsize=9)
    for x,party in zip([.23,.46,.69],PARTIES):
        if party in icons:
            icon = icons[party]
            axes[0].add_artist(AnnotationBbox(OffsetImage(icon,zoom=13/icon.width),(x,.977),
                                  xycoords=fig.transFigure,frameon=False,pad=0,annotation_clip=False))
        else:
            fig.add_artist(Line2D([x],[.977],transform=fig.transFigure,ls="",marker="o",
                                  color=COLORS[1],mfc="none",ms=6))
        fig.text(x+.018,.977,"CES "+party,va="center",fontsize=9)
    for ext in ("png","pdf"):
        fig.savefig(OUT/f"party_net_stance.{ext}",dpi=200,bbox_inches="tight",pad_inches=.08)
    plt.close(fig)


if __name__ == "__main__":
    main()
