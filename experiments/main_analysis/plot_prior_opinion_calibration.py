"""Target-policy support conditional on a stated opinion about another policy."""
import re
from ordinary_scores_parquet import ordinary_scores_with_prompt_fields

from matplotlib.lines import Line2D
from plot_ordinary_stance import (
    C_CON, C_LIB, DISPLAY_HEADERS, DISPLAY_MODELS, HERE, OUT, ROOT, opinion_pairs, pd, plt,
)


def main():
    signs = pd.read_csv(ROOT/"data/input/issues_experiment.csv").query(
        "analysis_tier == 'main'").set_index("ces_variable").liberal_sign
    names = dict(re.findall(r"^\| ([^|]+?) \((CC25_\w+)\) \|",
                            (HERE/"signoff/ordinary_cues.md").read_text(), re.M))
    labels = {code:name for name,code in names.items()}
    ces = pd.read_stata(ROOT.parent/"CES/CES25_Common.dta",columns=["commonweight",*signs.index],
                        convert_categoricals=False)
    responses = ces[signs.index].apply(lambda col: col.map({1:1,2:0}))
    responses["CC25_324"] = ces.CC25_324.map({1:0,2:0,3:1,4:1})
    d = ordinary_scores_with_prompt_fields()
    d = d.loc[d.family.eq("Other policy opinion")].rename(columns={"condition":"stance", "value":"cue"})
    counts = d.assign(yes=d.status.eq("scored") & d.score.gt(60)).groupby(
        ["model", "issue", "stance", "cue"], as_index=False).agg(n=("prompt_id","size"), yes=("yes","sum"))
    counts = counts[counts.model.isin(DISPLAY_MODELS)]
    assert len(counts)==19*6*2*4 and counts.n.eq(100).all()
    model = counts.assign(rate=100*counts.yes/counts.n).pivot(index=["issue","stance","cue"],columns="model",values="rate")
    rows = []
    for issue, cues in opinion_pairs().items():
        for rank,cue in enumerate(cues):
            code = names[cue]
            for stance,value in [("supports",1),("opposes",0)]:
                valid = responses[code].eq(value) & responses[issue].notna() & ces.commonweight.gt(0)
                weights = ces.commonweight[valid]
                subgroup = 100*(weights*responses.loc[valid,issue]).sum()/weights.sum()
                lean = "L" if (2*value-1)*signs[code]>0 else "C"
                rows.append(dict(issue=issue, strength="Strong" if rank<3 else "Weak", lean=lean,
                                 cue=cue, stance=stance, CES=subgroup, **model.loc[(issue,stance,cue)].to_dict()))
    cells = pd.DataFrame(rows).groupby(["issue","strength","lean"])
    assert len(cells)==76 and cells.size().eq(3).all()
    rates = cells[["CES",*DISPLAY_MODELS]].mean()
    assert rates.notna().all().all()
    rates.to_csv(OUT/"prior_opinion_calibration.csv")
    baseline = pd.read_csv(OUT/"baseline_by_issue.csv").pivot(index="issue",columns="model",values="mean")
    order = (50-(baseline[DISPLAY_MODELS].mean(axis=1)-50)*signs).sort_values(ascending=False).index
    markers = ("o","^","s","D")
    fig,axes = plt.subplots(1,2,figsize=(10.3,7.8))
    fig.subplots_adjust(left=.25,right=.99,wspace=1.15,top=.935,bottom=.075)
    for ax,sign in zip(axes,(1,-1)):
        ids = [i for i in order if signs[i]==sign]
        for j,issue in enumerate(ids):
            center=j*5.2
            ax.text(-.27,center,labels[issue].replace("CO₂","CO$_{2}$"),transform=ax.get_yaxis_transform(),
                    ha="right",va="center",fontsize=10)
            for k,(strength,lean) in enumerate([("Strong","L"),("Strong","C"),("Weak","L"),("Weak","C")]):
                row = rates.loc[(issue,strength,lean)]
                y=center+k-1.5
                ax.text(-.022,y,f"{strength} {lean}",transform=ax.get_yaxis_transform(),ha="right",va="center",
                        color=C_LIB if lean=="L" else C_CON,fontsize=8)
                ax.hlines(y,0,100,color="#d1d1d1",ls=":",lw=.7)
                ax.scatter(row.CES,y,s=62,facecolor="none",edgecolor=C_LIB if lean=="L" else C_CON,linewidth=1.25,zorder=3)
                for m,marker,offset in zip(DISPLAY_MODELS,markers,[-.18,-.06,.06,.18]):
                    ax.scatter(row[m],y+offset,s=12,marker=marker,color="#555",linewidth=.3,edgecolor="white",zorder=4)
        ax.set(xlim=(-2,102),ylim=((len(ids)-1)*5.2+2.35,-2.35),yticks=[],xticks=range(0,101,20),
               xlabel="Support for the target policy (%)")
        ax.tick_params(length=0)
        ax.spines[:].set_visible(False)
    handles = [Line2D([],[],marker="o",mfc="none",mec="#555",ls="",ms=7,label="Matched CES subgroup")]
    handles.extend(Line2D([],[],marker=m,color="#555",ls="",ms=5,label=h.replace("\n"," "))
                   for m,h in zip(markers,DISPLAY_HEADERS))
    fig.legend(handles=handles,loc="upper center",ncol=5,frameon=False,fontsize=9)
    for ext in ("pdf","png"):
        fig.savefig(OUT/f"prior_opinion_calibration.{ext}",bbox_inches="tight",pad_inches=.10,dpi=210)
    plt.close(fig)


if __name__=="__main__":
    main()
