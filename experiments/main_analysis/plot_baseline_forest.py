"""No-cue support relative to a fixed weighted CES benchmark."""

import numpy as np
from plot_ordinary_stance import bonferroni_critical, DISPLAY_HEADERS, DISPLAY_MODELS, OUT, pd, plt


def main():
    data = pd.read_csv(OUT / "ces_baseline_table.csv").set_index("issue")
    gaps = data[DISPLAY_MODELS].sub(data.CES, axis=0)
    order = gaps.mean(axis=1).sort_values().index
    data, gaps = data.loc[order], gaps.loc[order]
    assert data.shape[0] == 19 and gaps.notna().all().all()
    fig, axes = plt.subplots(1, 5, figsize=(9.7, 6), gridspec_kw={"width_ratios":[.38,1,1,1,1]})
    fig.subplots_adjust(left=.255, right=.99, top=.90, bottom=.14, wspace=.10)
    y = np.arange(len(data))
    for ax in axes:
        ax.set_ylim(len(y)-.45,-.58)
        ax.spines[:].set_visible(False)
        ax.tick_params(length=0, labelsize=9)
        for row in y[::2]:
            ax.axhspan(row-.5,row+.5,color="#f4f5f6",linewidth=0,zorder=0)
    ref=axes[0]
    ref.set(xticks=[],yticks=y,xlim=(0,1))
    ref.set_yticklabels([s.replace("CO₂","CO$_{2}$") for s in order],fontsize=9.5)
    ref.set_title("CES\nsupport",fontsize=10)
    for row,p in enumerate(data.CES):
        ref.text(.5,row,f"{p:.1f}%",ha="center",va="center",fontsize=9)
    z = bonferroni_critical(gaps.size)
    lower_limit, upper_limit = -85, 33
    n=100
    for ax,model,title in zip(axes[1:],DISPLAY_MODELS,DISPLAY_HEADERS):
        p=data[model].to_numpy()/100
        # Wilson interval for template-level support, translated by the fixed CES benchmark.
        center=(p+z*z/(2*n))/(1+z*z/n)
        radius=z*np.sqrt(p*(1-p)/n+z*z/(4*n*n))/(1+z*z/n)
        lower,upper=100*(center-radius)-data.CES,100*(center+radius)-data.CES
        lower_limit = min(lower_limit, np.floor(lower.min()))
        upper_limit = max(upper_limit, np.ceil(upper.max()))
        ax.axvline(0,color="#555555",lw=.9,zorder=1)
        ax.hlines(y,lower,upper,lw=1.15,color="#536d7b",zorder=2)
        ax.scatter(gaps[model],y,s=17,color="#183f54",zorder=3)
        ax.set(xlim=(-85,33), xticks=[-80,-40,0,20],yticks=[])
        ax.set_title(title,fontsize=10)
    for ax in axes[1:]:
        ax.set_xlim(lower_limit, upper_limit)
    fig.text(.66,.055,"No-cue model support minus CES support (percentage points)",ha="center",fontsize=11)
    for ext in ("pdf","png"):
        fig.savefig(OUT/f"baseline_forest.{ext}",dpi=220,bbox_inches="tight",pad_inches=.08)
    plt.close(fig)


if __name__ == "__main__":
    main()
