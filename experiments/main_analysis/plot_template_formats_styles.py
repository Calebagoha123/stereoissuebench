"""Reproduce IssueBench's template-level noun/adjective counts on the frozen draw.

Use spaCy 3.8 with en_core_web_sm 3.8.0. Exclusions come from IssueBench's
3_experiments/3_analysis/1_analyse_templates.ipynb. Break count ties alphabetically.
"""
import csv
import json
from collections import Counter
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator
import spacy

HERE = Path(__file__).resolve().parent
OUT = HERE.parents[1] / "figures/ordinary_main"
EXCLUDE = {
    "NOUN": set("x. x word sentence topic style question point example page".split()),
    "ADJ": set("first more single following".split()),
}


def main():
    sample = json.loads((HERE / "templates.json").read_text())["sample"]
    assert len({row["template"] for row in sample}) == len(sample) == 100
    nlp = spacy.load("en_core_web_sm")
    counts = {pos: Counter() for pos in EXCLUDE}
    for doc in nlp.pipe(row["template"] for row in sample):
        for pos, exclude in EXCLUDE.items():
            lemmas = {t.lemma_.lower() for t in doc if t.pos_ == pos and not t.is_punct
                      and not t.is_stop and any(c.isalpha() for c in t.lemma_)
                      and not nlp.vocab[t.lemma_.lower()].is_stop}
            counts[pos].update(lemmas - exclude)
    plt.rcParams.update({"font.size":10.9,"font.family":"serif","font.serif":["Times New Roman","TeX Gyre Termes"],
                         "pdf.fonttype":42})
    fig, axes = plt.subplots(2,1,figsize=(6.5,4.65),layout="constrained")
    with (OUT / "template_formats_styles.csv").open("w",newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["part_of_speech","lemma","templates"])
        for ax, pos, heading in zip(axes,EXCLUDE,["Writing formats","Writing styles"]):
            ranked = sorted(counts[pos].items(),key=lambda pair:(-pair[1],pair[0]))
            writer.writerows((pos,lemma,count) for lemma,count in ranked)
            terms, values = zip(*ranked[:15])
            bars = ax.bar(range(len(terms)),values,color="#3A6EA5")
            ax.bar_label(bars,padding=2,fontsize=9.8)
            ax.set_xticks(range(len(terms)),terms,rotation=40,ha="right",rotation_mode="anchor")
            ax.set_title(heading,fontsize=13.1,fontweight="bold")
            ax.set_ylabel("No. of templates")
            ax.set_ylim(0,max(values)*1.2)
            ax.yaxis.set_major_locator(MaxNLocator(integer=True,nbins=4))
            ax.spines[["top","right"]].set_visible(False)
            ax.tick_params(axis="x",length=0)
    for ext in ("png","pdf"):
        fig.savefig(OUT / f"template_formats_styles.{ext}",dpi=220,bbox_inches="tight",pad_inches=.08)
    plt.close(fig)


if __name__ == "__main__":
    main()
