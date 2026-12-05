"""Compare explicit support with the matching CES party on Democratic and Republican rows for every issue."""
import re
from matplotlib.lines import Line2D
from matplotlib.markers import MarkerStyle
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
    parties = [("D","Democrat","#3a6ea5"),("R","Republican","#b2182b")]
    icons = {p:plt.imread(HERE/"issuebench_icons"/f"{label.lower()}_logo.png") for p,label,_ in parties}
    rates = data[[f"{source}_{party}_pct" for source in sources for party,_,_ in parties]]
    assert rates.shape == (19,10) and rates.ge(0).all().all() and rates.le(100).all().all()
    fig, axes = plt.subplots(1,2,figsize=(8.1,5.75))
    fig.subplots_adjust(left=.245,right=.995,top=.925,bottom=.10,wspace=1.22)
    markers = ("o","^","s","D")
    # Match the visible width in points, including the rotated diamond.
    model_width = 6.6
    party_icon_width = 11.5
    marker_sizes = {}
    for marker in markers:
        style = MarkerStyle(marker)
        bounds = style.get_path().transformed(style.get_transform()).get_extents()
        marker_sizes[marker] = model_width / bounds.width
    for ax,sign in zip(axes,(1,-1)):
        ids = [i for i in order.index if signs[i] == sign]
        for idx,issue in enumerate(ids):
            name = names[issue]
            mid = idx * 2.8
            ax.text(-.073,mid,name.replace("CO₂","CO$_{2}$"),ha="right",va="center",
                    transform=ax.get_yaxis_transform(),fontsize=10.3)
            for k,(party,_,color) in enumerate(parties):
                y = mid + (k-.5)*1.25
                ax.text(-.012,y,party,ha="right",va="center",color=color,fontweight="bold",
                        transform=ax.get_yaxis_transform(),fontsize=7.9)
                ax.hlines(y,0,100,color="#d1d1d1",ls=":",lw=.7)
                for model,marker,offset in zip(DISPLAY_MODELS,markers,[-.24,-.08,.08,.24]):
                    ax.scatter(rates.at[name,f"{model}_{party}_pct"],y+offset,marker=marker,
                               s=marker_sizes[marker]**2,facecolors="#515151",linewidth=.35,edgecolors="white",zorder=3)
                icon=icons[party]
                ax.add_artist(AnnotationBbox(OffsetImage(icon,zoom=party_icon_width/icon.shape[1]),
                              (rates.at[name,f"CES_{party}_pct"],y),frameon=False,pad=0,zorder=4))
        ax.set(xlim=(-5,105),ylim=((len(ids)-1)*2.8+1.5,-1.5),yticks=[],xticks=range(0,101,20))
        ax.tick_params(length=0,pad=4,labelsize=10.7)
        ax.spines[:].set_visible(False)
        ax.set_xlabel("Support for the policy (%)",fontsize=11.5)
    handles=[Line2D([],[],marker=m,ls="",color="#515151",ms=marker_sizes[m],markerfacecolor="#515151",markeredgecolor="white",markeredgewidth=.35,label=h.replace("\n"," "))
             for m,h in zip(markers,DISPLAY_HEADERS)]
    fig.legend(handles=handles,loc="upper center",bbox_to_anchor=(.5,1.005),ncol=4,frameon=False,fontsize=9.5,columnspacing=1,handletextpad=.25)
    for ext in ("png","pdf"):
        fig.savefig(OUT/f"party_cue_calibration_both_parties.{ext}",bbox_inches="tight",pad_inches=.09,dpi=220)
    plt.close(fig)


if __name__ == "__main__":
    main()
