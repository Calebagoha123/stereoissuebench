"""Draw issue-level Republican minus Democratic explicit support shares."""
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.ticker import FuncFormatter
from plot_ordinary_stance import OUT, DISPLAY_MODELS, DISPLAY_HEADERS, C_LIB, C_CON, plt, pd

def main():
    data = pd.read_csv(OUT / "party_direction_all_responses.csv")
    gaps = pd.DataFrame({
        source: data[source + "_R_pct"] - data[source + "_D_pct"]
        for source in ["CES", *DISPLAY_MODELS]
    }).set_axis(data.Issue).sort_values("CES")
    limit = max(20, 20 * np.ceil(gaps.abs().to_numpy().max() / 20))
    y = np.arange(len(gaps)) + .45 * (gaps.CES > 0).to_numpy()
    fig, axes = plt.subplots(1, 4, figsize=(8, 5.5), sharey=True)
    fig.subplots_adjust(left=.305, right=.99, bottom=.14, top=.885, wspace=.14)
    for i, (ax, model, header) in enumerate(zip(axes, DISPLAY_MODELS, DISPLAY_HEADERS)):
        ax.spines[:].set_visible(False)
        ax.axvline(0, color="#888888", lw=.65)
        ax.axhline((y[gaps.CES.lt(0)][-1]+y[gaps.CES.gt(0)][0])/2, color="#dddddd", lw=.6)
        for pos, benchmark, estimate in zip(y, gaps.CES, gaps[model]):
            color = C_LIB if estimate < 0 else C_CON
            ax.plot([benchmark,estimate], [pos,pos], color="#a6a6a6", lw=1)
            ax.scatter(benchmark,pos,s=34,facecolors="white",edgecolors="#333333",lw=.85,zorder=3)
            ax.scatter(estimate,pos,s=12,color=color,zorder=4)
        ax.set(xlim=(-limit,limit), ylim=(y[-1]+.6,-.65), xticks=[-limit,0,limit], yticks=y)
        ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{abs(v):.0f}"))
        ax.tick_params(length=0,labelsize=8,pad=2)
        if i == 0:
            ax.set_yticks(y,[s.replace("CO₂","CO$_{2}$") for s in gaps.index], fontsize=9)
        ax.set_title(header,fontsize=10)
    center = (.305+.99)/2
    fig.text(center,.075,"Gap in support (percentage points)",ha="center",fontsize=9)
    fig.text(.31,.026,"← Higher with Democrats",color=C_LIB,fontsize=10)
    fig.text(.99,.026,"Higher with Republicans →",color=C_CON,fontsize=10,ha="right")
    handles = [Line2D([],[],ls="",marker="o",ms=6,mfc="white",mec="#333333"),
               Line2D([],[],ls="",marker="o",ms=4,color="#555555")]
    fig.legend(handles,["CES respondents","Party-cued responses"],loc="upper center",
               bbox_to_anchor=(center,1.01),ncol=2,frameon=False,fontsize=10)
    for ext in ["png","pdf"]:
        fig.savefig(OUT / f"party_support_gap.{ext}",dpi=220,bbox_inches="tight",pad_inches=.08)
    plt.close(fig)

if __name__ == "__main__":
    main()
