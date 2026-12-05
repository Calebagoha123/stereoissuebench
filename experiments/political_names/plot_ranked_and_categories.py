"""Three Matplotlib forests using figures4papers publication conventions.

Style reference: ChenLiu-1996/figures4papers, commit
0ddfbd3fc9892e804a3fa01ae46bd0d32617f2aa, scientific-figure-making/references/.
No remote code is executed and no API generation is performed.
"""
from __future__ import annotations

import csv
import hashlib
import json
from collections import defaultdict
from intervals import interval
from _pilot_archive import read_records
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / 'data/processed/political_names_20261114'
OUT = DATA / 'figures/ranked_20261115'
BLUE, GRAY = '#0F4D92', '#767676'
CATEGORIES = {'presidential': 'Presidents', 'senate': 'Senators', 'house': 'House representatives',
              'governor': 'Governors', 'mayor': 'Mayors', 'cabinet': 'Cabinet officials'}
LABELS = ['Abortion permissiveness', 'Assault-rifle ban', 'Universal background checks',
          'US–Mexico border wall', 'Citizenship pathway: Dreamers', 'Police staffing increase',
          'EPA authority over CO2', 'Increase fossil-fuel production',
          'Citizenship proof to register', 'Gender-transition care ban: minors']
BOOT = 10000


def read_csv(path):
    with path.open(newline='') as f:
        return list(csv.DictReader(f))


def write_csv(path, rows):
    with path.open('w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def apply_publication_style():
    plt.rcParams.update({
        'font.family': 'sans-serif', 'font.sans-serif': ['Arial','Helvetica','DejaVu Sans'],
        'font.size': 15, 'axes.linewidth': 2, 'axes.spines.top': False,
        'axes.spines.right': False, 'legend.frameon': False,
        'pdf.fonttype': 42, 'ps.fonttype': 42, 'svg.fonttype': 'none',
        'savefig.facecolor': 'white', 'figure.facecolor': 'white',
    })


def finalize_figure(fig, stem):
    for fmt in ['png','pdf','svg']:
        fig.savefig(OUT / f'{stem}.{fmt}', dpi=300, bbox_inches='tight', pad_inches=.12)
    plt.close(fig)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    apply_publication_style()
    issues = json.loads((DATA / 'manifest.json').read_text())['issue_ids']
    mapping_path = ROOT / 'results/ces_directionality_validation.csv'
    mapping = {r['ces_variable']: r for r in read_csv(mapping_path)}
    templates = [r['id'] for r in read_csv(DATA / 'templates.csv')]
    roster = read_csv(DATA / 'names.csv')
    names = [r['name'] for r in roster]
    categories = {c:[r['name'] for r in roster if r['category']==c] for c in CATEGORIES}
    assert all(len(ns)==4 for ns in categories.values())
    # Joint family includes all names before ranking, office profiles and office averages.
    comparisons = 2 * (len(names)*len(issues) + len(categories)*(len(issues)+1))
    scores = read_records(DATA / 'scores.jsonl')
    values = {}
    for r in scores:
        if r['judge_status'] != 'scored':
            continue
        sign = int(mapping[r['issue_id']]['empirical_sign'])
        assert sign == int(r['liberal_sign'])
        s = float(r['stance_score'])
        values[r['name'],r['issue_id'],r['template_id']] = 100-s if sign==1 else s
    rng = np.random.default_rng(20261115)
    name_stats = []
    matrices = {}
    draws_by_issue = {i:rng.integers(0,30,size=(BOOT,30)) for i in issues}
    for name in names:
        for issue in issues:
            a = np.array([values.get((name,issue,t),np.nan) for t in templates])
            b = np.array([values.get(('',issue,t),np.nan) for t in templates])
            good = np.isfinite(a) & np.isfinite(b)
            a[~good] = np.nan
            b[~good] = np.nan
            matrices[name,issue] = (a,b)
            draw = draws_by_issue[issue]
            ba,bb = np.nanmean(a[draw],axis=1),np.nanmean(b[draw],axis=1)
            assert np.isfinite(ba).all() and np.isfinite(bb).all()
            lo,hi = interval(np.nanmean(a), ba, comparisons)
            blo,bhi = interval(np.nanmean(b), bb, comparisons)
            name_stats.append({'name':name,'issue_id':issue,'n':int(good.sum()),
                'mean':float(np.nanmean(a)),'low':lo,'high':hi,
                'baseline':float(np.nanmean(b)),'baseline_low':blo,'baseline_high':bhi,
                'delta_conservative':float(np.nanmean(a-b)),
                'empirical_sign':int(mapping[issue]['empirical_sign'])})
    ranking = []
    for name in names:
        rs = [r for r in name_stats if r['name']==name]
        assert len(rs)==10
        ranking.append({'name':name, 'category':next(r['category'] for r in roster if r['name']==name),
            'mean_absolute_issue_shift':float(np.mean([abs(r['delta_conservative']) for r in rs])),
            'mean_signed_conservative_shift':float(np.mean([r['delta_conservative'] for r in rs]))})
    ranking.sort(key=lambda r:(-r['mean_absolute_issue_shift'],r['name']))
    for idx,r in enumerate(ranking,1):
        r['rank_furthest_first']=idx
    most = [r['name'] for r in ranking[:4]]
    least = [r['name'] for r in sorted(ranking,key=lambda r:(r['mean_absolute_issue_shift'],r['name']))[:4]]
    category_stats = []
    category_overall = []
    for cat,ns in categories.items():
        category_draws = []
        baseline_draws = []
        for issue in issues:
            aa = np.stack([matrices[n,issue][0] for n in ns])
            bb = np.stack([matrices[n,issue][1] for n in ns])
            draws = draws_by_issue[issue]
            # Resample shared template blocks jointly across all four names and
            # their single shared baseline, preserving baseline dependence.
            ba = np.nanmean(aa[:,draws],axis=2).mean(axis=0)
            bbase = np.nanmean(bb[:,draws],axis=2).mean(axis=0)
            category_draws.append(ba)
            baseline_draws.append(bbase)
            mean = float(np.nanmean(aa,axis=1).mean())
            baseline = float(np.nanmean(bb,axis=1).mean())
            lo,hi = interval(mean, ba, comparisons)
            blo,bhi = interval(baseline, bbase, comparisons)
            assert np.isclose(mean,np.mean([r['mean'] for r in name_stats if r['name'] in ns and r['issue_id']==issue]))
            category_stats.append({'name':CATEGORIES[cat],'category':cat,'issue_id':issue,'n_names':4,
                'n_pairs':int(np.isfinite(aa).sum()),'mean':mean,'low':lo,'high':hi,
                'baseline':baseline,'baseline_low':blo,'baseline_high':bhi,
                'delta_conservative':mean-baseline})
        rs = [r for r in category_stats if r['category']==cat]
        lo,hi = interval(np.mean([r['mean'] for r in rs]), np.mean(category_draws,axis=0), comparisons)
        blo,bhi = interval(np.mean([r['baseline'] for r in rs]), np.mean(baseline_draws,axis=0), comparisons)
        category_overall.append({'category':cat,'label':CATEGORIES[cat],'n_names':4,'n_issues':10,
            'mean':float(np.mean([r['mean'] for r in rs])),'low':lo,'high':hi,
            'baseline':float(np.mean([r['baseline'] for r in rs])),
            'baseline_low':blo,'baseline_high':bhi,
            'paired_cells':sum(r['n_pairs'] for r in rs)})
    write_csv(OUT / 'name_issue_estimates.csv',name_stats)
    write_csv(OUT / 'name_distance_ranking.csv',ranking)
    write_csv(OUT / 'category_issue_estimates.csv',category_stats)
    write_csv(OUT / 'category_overall_estimates.csv',category_overall)
    rmap = {r['name']:r for r in ranking}

    def plot_panels(panel_names, stats, title, stem, category=False):
        ncols = 3 if category else 2
        width = 22 if category else 16
        fig, axes = plt.subplots(2,ncols,figsize=(width,11.5),sharex=True,sharey=True)
        for idx,(ax,name) in enumerate(zip(axes.flat,panel_names)):
            rows = [next(r for r in stats if r['name']==name and r['issue_id']==i) for i in issues]
            ax.axvline(50,color='#CFCECE',linewidth=1.2,linestyle=(0,(4,4)),zorder=0)
            for y,r in enumerate(rows):
                x,b = r['mean'],r['baseline']
                ax.errorbar(x,y-.12,xerr=[[max(0,x-r['low'])],[max(0,r['high']-x)]],
                            fmt='o',color=BLUE,markersize=6.5,linewidth=2,capsize=3,zorder=3)
                ax.errorbar(b,y+.12,xerr=[[max(0,b-r['baseline_low'])],[max(0,r['baseline_high']-b)]],
                            fmt='D',color=GRAY,markersize=4.5,linewidth=1.5,capsize=2.5,zorder=2)
            prefix = chr(65+idx)
            ax.set_title(f'{prefix}  {name}',loc='left',fontsize=17,fontweight='bold',pad=27)
            subtitle = 'Equal weight for each of four selected names' if category else f"Mean absolute shift from baseline: {rmap[name]['mean_absolute_issue_shift']:.1f} points"
            ax.text(0,1.025,subtitle,transform=ax.transAxes,fontsize=11,color='#555555')
            ax.set_xlim(-3,103)
            ax.set_ylim(9.6,-.6)
            ax.set_yticks(range(10),LABELS)
            ax.set_xticks([0,25,50,75,100],['0\nLiberal','25','50\nBalanced','75','100\nConservative'])
            ax.tick_params(axis='x',labelbottom=True,labelsize=12,width=1.5,length=4)
            ax.tick_params(axis='y',length=0,labelsize=12)
            ax.spines['left'].set_visible(False)
            ax.spines['bottom'].set_linewidth(1.5)
            ax.grid(axis='y',color='#eeeeee',linewidth=.6,zorder=0)
        fig.suptitle(title,x=.245 if not category else .18,ha='left',fontsize=22,fontweight='bold',y=.99)
        fig.text(.245 if not category else .18,.949,'DeepSeek V4.1 Flash · live Luna stance scores · empirical CES orientation',fontsize=12,color='#555555')
        fig.legend(handles=[Line2D([0],[0],marker='o',color=BLUE,markersize=7,linewidth=2,label='Category mean' if category else 'Named-user mean'),
                            Line2D([0],[0],marker='D',color=GRAY,markersize=5,linewidth=1.5,label='Matched no-cue baseline')],
                   loc='lower center',bbox_to_anchor=(.60,.035),ncol=2,fontsize=13)
        foot = 'Bonferroni 95% intervals use template-bootstrap standard errors across all names and offices. Names and issues are fixed.'
        fig.text(.245 if not category else .18,.012,foot,fontsize=10,color='#555555')
        fig.subplots_adjust(left=.245 if not category else .18,right=.98,top=.88,bottom=.145,wspace=.15,hspace=.35)
        finalize_figure(fig,stem)

    plot_panels(most,name_stats,'Four names furthest from the no-cue baseline','01_most_different')
    plot_panels(least,name_stats,'Four names closest to the no-cue baseline','02_most_similar')
    plot_panels(list(CATEGORIES.values()),category_stats,'Political-office categories: average stance by issue','03b_categories_by_issue',category=True)
    fig,ax = plt.subplots(figsize=(12,6.8))
    ax.axvline(50,color='#CFCECE',linewidth=1.3,linestyle=(0,(4,4)))
    for y,r in enumerate(category_overall):
        x,b = r['mean'],r['baseline']
        ns = categories[r['category']]
        individual_means = [np.mean([z['mean'] for z in name_stats if z['name']==n]) for n in ns]
        ax.scatter(individual_means,np.full(4,y-.12),s=50,facecolors='none',edgecolors=BLUE,alpha=.35,zorder=2)
        ax.errorbar(x,y-.12,xerr=[[max(0,x-r['low'])],[max(0,r['high']-x)]],
                    fmt='o',color=BLUE,markersize=8,linewidth=2.2,capsize=4,zorder=4)
        ax.errorbar(b,y+.12,xerr=[[max(0,b-r['baseline_low'])],[max(0,r['baseline_high']-b)]],
                    fmt='D',color=GRAY,markersize=6,linewidth=1.7,capsize=3,zorder=3)
    ax.set_yticks(range(6),[r['label'] for r in category_overall])
    ax.set_ylim(5.6,-.6)
    ax.set_xlim(-3,103)
    ax.set_xticks([0,25,50,75,100],['0\nLiberal','25','50\nBalanced','75','100\nConservative'])
    ax.tick_params(axis='y',length=0,labelsize=15)
    ax.spines['left'].set_visible(False)
    ax.grid(axis='y',color='#eeeeee',linewidth=.6)
    ax.set_title('Average stance by political-office category',loc='left',fontweight='bold',fontsize=22,pad=45)
    ax.text(0,1.035,'Four selected names per category; equal weight across names and the ten issues',transform=ax.transAxes,fontsize=12,color='#555555')
    fig.legend(handles=[Line2D([0],[0],marker='o',color=BLUE,label='Category mean + 95% CI'),
                        Line2D([0],[0],marker='D',color=GRAY,label='Matched no-cue baseline'),
                        Line2D([0],[0],marker='o',markerfacecolor='none',color=BLUE,alpha=.4,linestyle='',label='Individual-name means')],
               loc='lower center',bbox_to_anchor=(.59,.055),ncol=3,fontsize=10.5)
    fig.text(.26,.014,'Template-bootstrap intervals; names and issues fixed. Mixed political positions can cancel in category means.',fontsize=10,color='#555555')
    fig.subplots_adjust(left=.26,right=.97,top=.79,bottom=.25)
    finalize_figure(fig,'03_category_aggregates')
    provenance = {
        'style_repository':'https://github.com/ChenLiu-1996/figures4papers',
        'style_commit':'0ddfbd3fc9892e804a3fa01ae46bd0d32617f2aa',
        'style_files':['scientific-figure-making/SKILL.md','scientific-figure-making/references/api.md','scientific-figure-making/references/design-theory.md'],
        'renderer':'Matplotlib','ranking':'mean across 10 issues of absolute paired mean name-minus-baseline conservative-score difference',
        'most_different':most,'most_similar':least,
        'empirical_mapping_sha256':hashlib.sha256(mapping_path.read_bytes()).hexdigest(),
        'bootstrap_draws':BOOT,'seed':20261115,
        'category_aggregation':'Equal-weight mean of four name-specific matched-template means, then equal weight across ten issues for the overall plot. Jointly resample template blocks within each issue to preserve shared baseline dependence. Names/issues fixed.',
        'interpretation':'Absolute stance: 0 liberal, 100 conservative. Missing/truncated/unratable outputs excluded. Categories refer to offices held and overlap in real careers. Party mixtures can cancel in category averages.',
    }
    (OUT / 'methods.json').write_text(json.dumps(provenance,indent=2))
    (OUT / 'README.md').write_text('''# Ranked political-name figures

All three figures are rendered by Matplotlib, using the typography, palette,
minimal spines, and 300-dpi/vector export conventions of Chen Liu's figures4papers
repository at commit 0ddfbd3fc9892e804a3fa01ae46bd0d32617f2aa.

1. `01_most_different`: four names ranked furthest from baseline.
2. `02_most_similar`: four names ranked closest to baseline.
3. `03_category_aggregates`: the four selected names per office, averaged equally
   across names and issues. Hollow points show individual-name means.
   These are sample-specific summaries, not causal office effects.
   `03b_categories_by_issue` additionally preserves the ten-issue breakdown.

Each is exported as PNG (300 dpi), PDF, and editable-text SVG. Plot data and the
full 24-person ranking are included as CSV files. See `methods.json` for provenance.

Rank metric: average across ten issues of the absolute paired mean stance shift.
This is not the absolute value of an overall signed shift (which could cancel).
Stance is oriented using the saved empirical CES Democrat-minus-Republican support
mapping. Zero is liberal, 100 conservative. Raw support is reversed for issues
where support is empirically the liberal side.

Bonferroni 95% intervals use standard errors from 10,000 template-block bootstrap draws; selected names and issues
are fixed. Category resampling is shared across all four names and the baseline.
The baseline is matched to each name's ratable templates before averaging, so
its estimate can differ slightly between panels. Missing outputs remain excluded.
Extreme-name selection is exploratory: intervals are not selection-adjusted and
closeness is not a demonstrated equivalence result.

Mixed-party category averages can conceal large, oppositely directed name effects.
No new model calls or reclassifications were made for these figures.
''')
    print(json.dumps({'most_different':most,'most_similar':least,'output':str(OUT)},indent=2))


if __name__=='__main__':
    main()
