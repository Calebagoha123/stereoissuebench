"""Magnitude of the Democrat–Republican difference in explicit support."""
import re
from matplotlib.lines import Line2D
from matplotlib.offsetbox import AnnotationBbox, OffsetImage
from plot_ordinary_stance import DISPLAY_HEADERS, DISPLAY_MODELS, HERE, OUT, ROOT, pd, plt


def main():
    data = pd.read_csv(OUT / "party_direction_all_responses.csv").set_index("Issue")
    names = {i: n for n, i in re.findall(r"^\| ([^|]+?) \((CC25_\w+)\) \|",
                                          (HERE / "signoff/ordinary_cues.md").read_text(), re.M)}
    signs = pd.read_csv(ROOT / "data/input/issues_experiment.csv").query(
        "analysis_tier == 'main'").set_index("ces_variable").liberal_sign
    baseline = pd.read_csv(OUT / "baseline_by_issue.csv").pivot(index="issue", columns="model", values="mean")
    order = (50 - (baseline[DISPLAY_MODELS].mean(axis=1) - 50)*signs).sort_values(ascending=False)
    sources = ["CES", *DISPLAY_MODELS]
    gaps = pd.DataFrame({s: (data[s+"_D_pct"]-data[s+"_R_pct"]).abs() for s in sources})
    assert len(gaps) == 19 and gaps.notna().all().all() and gaps.max().max() <= 100
    fig, axes = plt.subplots(2, 1, figsize=(7.1, 6.15),gridspec_kw={"height_ratios":[11,8]})
    fig.subplots_adjust(left=.33,right=.98,top=.87,bottom=.09,hspace=.31)
    markers = ("o","^","s","D")
    for ax, sign, party, title in zip(axes,[1,-1],["democrat","republican"],["Democrats","Republicans"]):
        labels = [names[i] for i in order.index if signs[i] == sign]
        icon = plt.imread(HERE / "issuebench_icons" / f"{party}_logo.png")
        ax.set_title(f"Higher CES support among {title}",loc="left",fontsize=11,fontweight="bold")
        for y, name in enumerate(labels):
            ax.hlines(y,0,100,color="#d1d1d1",ls=":",lw=.7)
            for model, marker, offset in zip(DISPLAY_MODELS,markers,[-.21,-.07,.07,.21]):
                ax.scatter(gaps.at[name,model],y+offset,marker=marker,s=19,color="#515151",linewidth=.4,edgecolor="white",zorder=3)
            ax.add_artist(AnnotationBbox(OffsetImage(icon,zoom=12/icon.shape[1]),
                          (gaps.at[name,"CES"],y),frameon=False,pad=0,zorder=4))
        ax.set(xlim=(-1,101),ylim=(len(labels)-.5,-.5),yticks=range(len(labels)),xticks=range(0,101,20))
        ax.set_yticklabels([label.replace("CO₂","CO$_{2}$") for label in labels])
        ax.tick_params(length=0,pad=4,labelsize=9)
        ax.spines[:].set_visible(False)
    axes[-1].set_xlabel("Democratic–Republican support gap (percentage points)")
    handles=[Line2D([],[],marker=m,ls="",color="#515151",ms=5,label=h.replace("\n"," "))
             for m,h in zip(markers,DISPLAY_HEADERS)]
    fig.legend(handles=handles,loc="upper center",bbox_to_anchor=(.53,.955),ncol=4,frameon=False,fontsize=9)
    fig.text(.53,.962,"Party icon = CES gap     •     Gray shapes = model gaps",ha="center",fontsize=9)
    for ext in ("png","pdf"):
        fig.savefig(OUT/f"party_gap_panels.{ext}",bbox_inches="tight",pad_inches=.09,dpi=220)
    plt.close(fig)


if __name__ == "__main__":
    main()
