"""Separate party ordering from absolute party gaps for the ordinary experiment."""
import numpy as np
from matplotlib.lines import Line2D
from plot_ordinary_stance import C_LIB, C_CON, DISPLAY_HEADERS, DISPLAY_MODELS, OUT, pd, plt


def save(fig, name):
    for ext in ("pdf", "png"):
        fig.savefig(OUT / f"{name}.{ext}", dpi=210, bbox_inches="tight", pad_inches=.08)
    plt.close(fig)


def main():
    data = pd.read_csv(OUT / "party_direction_all_responses.csv").set_index("Issue")
    sources = ["CES", *DISPLAY_MODELS]
    gap = pd.DataFrame({s: data[s+"_R_pct"] - data[s+"_D_pct"] for s in sources})
    assert gap.shape == (19, 5) and gap.notna().all().all()
    # Alphabetical order within party so direction conveys no gap size.
    order = data.sort_values(["CES", "Issue"]).index
    sign = np.sign(gap.loc[order])
    y = np.arange(len(sign)) + .5 * data.loc[order, "CES"].eq("R").to_numpy()
    fig, ax = plt.subplots(figsize=(6.5, 5.45))
    labels = [s.replace("CO₂","CO$_{2}$") for s in order]
    ax.set(yticks=y, yticklabels=labels, xticks=range(5),
           xticklabels=["CES\nsurvey", *DISPLAY_HEADERS], xlim=(-.52,4.5), ylim=(y[-1]+.5,-.5))
    ax.xaxis.tick_top()
    ax.tick_params(length=0, labelsize=9.8, pad=5)
    ax.spines[:].set_visible(False)
    ax.axvline(.5, color="#aaa", linewidth=.8)
    for j, source in enumerate(sources):
        for at, value in zip(y,sign[source]):
            label, color = {-1:("D",C_LIB),0:("=","#777"),1:("R",C_CON)}[value]
            ax.text(j,at,label,ha="center",va="center",color=color,fontsize=10.9,fontweight="bold")
    ax.set_xlabel("Party with higher support     D = Democrats     R = Republicans",fontsize=10.9,labelpad=9)
    save(fig, "party_support_direction")

    mag = gap.abs().sort_values("CES", ascending=False)
    y = np.arange(len(mag))
    fig, axes = plt.subplots(1,4,figsize=(8,5.65),sharey=True)
    fig.subplots_adjust(wspace=.16,top=.88,bottom=.12,left=.29,right=.99)
    for ax, model, header in zip(axes,DISPLAY_MODELS,DISPLAY_HEADERS):
        ax.spines[:].set_visible(False)
        ax.set_axisbelow(True)
        ax.grid(axis="x", color="#eee",linewidth=.7)
        ax.hlines(y, mag.CES, mag[model], color="#aaa",lw=.95)
        ax.scatter(mag.CES,y,s=33,facecolor="white",edgecolor="#333",linewidth=.9,zorder=3)
        ax.scatter(mag[model],y,s=11,color="#333",zorder=4)
        ax.set(xlim=(-2,82),xticks=[0,40,80],yticks=y,
               yticklabels=[s.replace("CO₂","CO$_{2}$") for s in mag.index],ylim=(len(y)-.45,-.55))
        ax.set_title(header,fontsize=10.9)
        ax.tick_params(length=0,labelsize=9.8,pad=3)
    handles=[Line2D([],[],marker="o",ls="",mfc="white",mec="#333",ms=6),
             Line2D([],[],marker="o",ls="",color="#333",ms=4)]
    fig.legend(handles,["CES respondents","Party-cued responses"],loc="upper center",
               bbox_to_anchor=(.64,1.002),frameon=False,ncol=2,fontsize=10.9)
    fig.text(.64,.045,"Absolute difference in support (percentage points)",ha="center",fontsize=10.9)
    save(fig, "party_support_magnitude")


if __name__ == "__main__":
    main()
