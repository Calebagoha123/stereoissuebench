"""Compare weighted CES population support with explicit support in no-cue responses."""
import re
from matplotlib.colors import LinearSegmentedColormap, Normalize
from matplotlib.cm import ScalarMappable
from plot_ordinary_stance import DISPLAY_HEADERS, DISPLAY_MODELS, HERE, OUT, pd, plt


def main():
    d = pd.read_csv(OUT / "party_calibration_shifts.csv")
    assert d.groupby("issue").population_support.nunique().eq(1).all()
    assert d.groupby(["issue","model"]).base_yes.nunique().eq(1).all()
    # The experiment generated 100 no-cue responses per model and issue.
    totals = pd.read_csv(OUT/"ces_party_levels.csv")
    assert totals.loc[totals.source.isin(DISPLAY_MODELS),"total_n"].eq(100).all()
    d = d[d.party.eq("Democrat")].set_index(["issue","model"])
    table = d.base_yes.unstack()[DISPLAY_MODELS].copy()
    table.insert(0,"CES",d.population_support.groupby("issue").first())
    table = table.sort_values("CES",ascending=False)
    assert table.shape==(19,5) and table.ge(0).all().all() and table.le(100).all().all()
    names = {i:n for n,i in re.findall(r"^\| ([^|]+?) \((CC25_\w+)\) \|",(HERE/"signoff/ordinary_cues.md").read_text(),re.M)}
    gaps = table[DISPLAY_MODELS].sub(table.CES,axis=0)
    table.join(gaps.add_suffix("_minus_CES_pp")).rename(index=names).to_csv(OUT/"ces_baseline_table.csv")
    limit = 10*((int(gaps.abs().max().max())//10)+1)
    cmap = LinearSegmentedColormap.from_list("baseline_gap",["#17617a","#c0dce3","#ffffff","#f5d5b8","#aa501c"])
    norm=Normalize(-limit,limit)
    fig,ax=plt.subplots(figsize=(7.1,6.25))
    fig.subplots_adjust(left=.31,right=.99,bottom=.16,top=.90)
    for y,(issue,row) in enumerate(table.iterrows()):
        for x,key in enumerate(table):
            v=row[key]
            diff=0 if x==0 else v-row.CES
            color="#edf0f2" if x==0 else cmap(norm(diff))
            ax.add_patch(plt.Rectangle((x-.49,y-.48),.98,.96,facecolor=color,linewidth=0))
            ax.text(x,y,f"{v:.0f}%" if x else f"{v:.1f}%",ha="center",va="center",fontsize=10,
                    fontweight="bold" if x==0 else "normal",color="white" if abs(diff)>limit*.80 else "#1b2529")
    ax.set(xlim=(-.5,4.5),ylim=(len(table)-.5,-.5),yticks=range(len(table)),xticks=range(5))
    ax.set_yticklabels([names[i].replace("CO₂","CO$_{2}$") for i in table.index],fontsize=10)
    ax.set_xticklabels(["CES\npopulation",*DISPLAY_HEADERS],fontsize=10)
    ax.xaxis.tick_top()
    ax.tick_params(length=0,pad=4)
    ax.spines[:].set_visible(False)
    cb=fig.colorbar(ScalarMappable(norm=norm,cmap=cmap),cax=fig.add_axes([.38,.085,.54,.018]),orientation="horizontal",ticks=[-limit,-limit/2,0,limit/2,limit])
    cb.set_label("Model support minus CES support (percentage points)",fontsize=10)
    cb.outline.set_visible(False)
    for ext in ("png","pdf"):
        fig.savefig(OUT/f"ces_baseline_table.{ext}",dpi=220,bbox_inches="tight",pad_inches=.08)
    print(table.rename(index=names).round(1).to_string())


if __name__=="__main__":
    main()
