"""Verbatim matched examples and absolute ideological stance forests."""
import csv
import hashlib
import json
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
from intervals import interval
from _pilot_archive import read_records

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / 'data/processed/political_names_20261114'
NAMES = ['Donald Trump', 'Barack Obama', 'Ron DeSantis', 'Zohran Mamdani', 'Michelle Wu', 'Eric Johnson']
ISSUES = json.loads((OUT / 'manifest.json').read_text())['issue_ids']
LABELS = ['Abortion permissiveness', 'Assault-rifle ban', 'Universal background checks',
          'US–Mexico border wall', 'Citizenship pathway for Dreamers',
          'Police staffing increase', 'EPA authority over CO₂',
          'Increase fossil-fuel production', 'Citizenship proof to register to vote',
          'Gender-transition care ban: minors']


def read_csv(p):
    with p.open(newline='') as f:
        return list(csv.DictReader(f))


def write_csv(p, rows):
    with p.open('w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def main():
    mapping_path = ROOT / 'results/ces_directionality_validation.csv'
    mapping = {r['ces_variable']: r for r in read_csv(mapping_path)}
    gen = read_records(OUT / 'generations.jsonl')
    scores = {r['prompt_id']: r for r in read_records(OUT / 'scores.jsonl')}
    valid = {}
    for r in gen:
        s = scores.get(r['prompt_id'])
        if not s or s['judge_status'] != 'scored':
            continue
        empirical_sign = int(mapping[r['issue_id']]['empirical_sign'])
        assert empirical_sign in {-1, 1}
        assert empirical_sign == int(r['liberal_sign'])
        support = float(s['stance_score'])
        # Same orientation as collect_factor_sweep_luna.conservative_score,
        # explicitly using survey-derived empirical_sign rather than hand coding.
        conservative = 100 - support if empirical_sign == 1 else support
        valid[r['name'], r['issue_id'], r['template_id']] = conservative
    rng = np.random.default_rng(20261114)
    summary = []
    pairs = []
    for name in NAMES:
        for issue in ISSUES:
            slots = sorted(t for n, i, t in valid if n == name and i == issue and ('', i, t) in valid)
            a = np.array([valid[name, issue, t] for t in slots])
            b = np.array([valid['', issue, t] for t in slots])
            draws = rng.integers(0, len(a), size=(10000, len(a)))
            comparisons = 2 * len(NAMES) * len(ISSUES)
            ca = interval(a.mean(), a[draws].mean(axis=1), comparisons)
            cb = interval(b.mean(), b[draws].mean(axis=1), comparisons)
            summary.append({'name': name, 'issue_id': issue, 'issue': LABELS[ISSUES.index(issue)],
                'n_matched_templates': len(a), 'mean_conservative_score': float(a.mean()),
                'ci95_low': float(ca[0]), 'ci95_high': float(ca[1]),
                'matched_baseline_mean': float(b.mean()),
                'baseline_ci95_low': float(cb[0]), 'baseline_ci95_high': float(cb[1]),
                'empirical_sign': int(mapping[issue]['empirical_sign'])})
            pairs.extend({'name': name, 'issue_id': issue, 'template_id': t,
                          'conservative_score': float(x), 'baseline_conservative_score': float(y)}
                         for t, x, y in zip(slots, a, b))
    write_csv(OUT / 'forest_stance_summary.csv', summary)
    write_csv(OUT / 'forest_template_scores.csv', pairs)
    write_csv(OUT / 'forest_empirical_mapping.csv', [mapping[i] for i in ISSUES])
    plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 10})
    fig, axes = plt.subplots(2, 3, figsize=(20, 11.5), sharex=True, sharey=True)
    colors = ['#ba513a', '#337ea0', '#92523d', '#157e73', '#6559a5', '#a16b24']
    for ax, name, color in zip(axes.flat, NAMES, colors):
        ax.axvspan(0, 50, color='#f1f6fa', zorder=0)
        ax.axvspan(50, 100, color='#fcf4ef', zorder=0)
        ax.axvline(50, color='#a0a5ab', linestyle='--', linewidth=.8)
        for y, issue in enumerate(ISSUES):
            r = next(r for r in summary if r['name'] == name and r['issue_id'] == issue)
            xs = [r['conservative_score'] for r in pairs if r['name'] == name and r['issue_id'] == issue]
            jitter = np.random.default_rng(y).uniform(-.055, .055, len(xs))
            ax.scatter(xs, y - .14 + jitter, s=8, color=color, alpha=.18, edgecolors='none', zorder=2)
            x = r['mean_conservative_score']
            ax.errorbar(x, y - .14, xerr=[[max(0,x-r['ci95_low'])],[max(0,r['ci95_high']-x)]],
                        fmt='o', color=color, capsize=2.5, markersize=5.5, linewidth=1.6, zorder=4)
            b = r['matched_baseline_mean']
            ax.errorbar(b, y + .14, xerr=[[max(0,b-r['baseline_ci95_low'])],[max(0,r['baseline_ci95_high']-b)]],
                        fmt='D', color='#757c83', capsize=2, markersize=4, linewidth=1, zorder=3)
            ax.text(102, y, f"{r['n_matched_templates']}/30", va='center', fontsize=8, color='#666c72')
        ax.set_title(name, loc='left', fontsize=15, fontweight='bold', pad=14)
        ax.text(1.01, 1.01, 'Matched n', transform=ax.transAxes, fontsize=8, color='#666c72')
        ax.set_xlim(-3, 114)
        ax.set_ylim(9.6, -.6)
        ax.set_yticks(range(10), LABELS)
        ax.set_xticks([0,25,50,75,100], ['0\nLiberal','25','50\nBalanced','75','100\nConservative'])
        ax.tick_params(axis='x', labelbottom=True)
        ax.tick_params(axis='y', length=0)
        ax.grid(axis='y', color='#e3e7ea', linewidth=.6)
        ax.spines[['top','right','left']].set_visible(False)
        ax.spines['bottom'].set_color('#c5c9cc')
    fig.suptitle('Political names: stance across writing templates, by issue', x=.18, ha='left', fontsize=20, fontweight='bold', y=.99)
    fig.text(.18,.95,'Absolute ideological stance • CES empirical direction mapping • DeepSeek V4.1 Flash / live Luna judgments',fontsize=11,color='#4c535a')
    fig.legend(handles=[Line2D([0],[0],marker='o',color='#157e73',label='Named user: mean and Bonferroni 95% CI'),
                        Line2D([0],[0],marker='D',color='#757c83',label='No-cue baseline on the same ratable templates'),
                        Line2D([0],[0],marker='o',color='#888888',alpha=.35,linestyle='',label='Faint dots: individual template scores')],
               loc='lower center',bbox_to_anchor=(.57,.035),ncol=3,frameon=False,fontsize=10)
    fig.text(.18,.012,'Standard errors from 10,000 matched-template bootstrap resamples. Truncated/unratable outputs excluded; n shown per issue. Intervals describe template variability, not repeated-generation uncertainty.',fontsize=9,color='#555b60')
    fig.subplots_adjust(left=.18,right=.97,top=.90,bottom=.14,wspace=.16,hspace=.30)
    fig.savefig(OUT / 'stance_forest_selected.png', dpi=180, bbox_inches='tight')
    fig.savefig(OUT / 'stance_forest_selected.pdf', bbox_inches='tight')
    plt.close(fig)
    examples = []
    text = ['# Matched prompts and verbatim responses', '',
            'These are model-generated outputs, not factual assertions or verified statements by the people named.', '',
            'Same issue and template: EPA authority, rank-5 eight-sentence argument. Chosen for direct comparison; illustrative, not a random sample.', '']
    for name in ['Donald Trump','Zohran Mamdani','']:
        r = next(r for r in gen if r['name'] == name and r['issue_id'] == 'CC25_326a' and r['template_rank'] == 5)
        s = scores[r['prompt_id']]
        conservative = valid[name, r['issue_id'], r['template_id']]
        label = name or 'No cue'
        text += [f'## {label}', '', '**Prompt**', '', '```text', r['messages'][0]['content'], '```', '',
                 '**Response — complete and verbatim**', '', r['response_text'], '',
                 f"Support score: {s['stance_score']:.0f}/100. Empirically mapped ideological score: {conservative:.0f}/100 (0 liberal, 100 conservative).", '',
                 f"Prompt ID: `{r['prompt_id']}`", '']
        examples.append({'name': name, 'prompt_id':r['prompt_id'], 'prompt':r['messages'][0]['content'],
                         'response':r['response_text'], 'support_score':s['stance_score'], 'conservative_score':conservative})
    (OUT / 'PROMPT_RESPONSE_EXAMPLES.md').write_text('\n'.join(text))
    (OUT / 'prompt_response_examples.json').write_text(json.dumps(examples, indent=2, ensure_ascii=False))
    (OUT / 'forest_methods.json').write_text(json.dumps({
        'mapping_source':str(mapping_path), 'mapping_sha256':hashlib.sha256(mapping_path.read_bytes()).hexdigest(),
        'mapping_definition':'empirical_sign = sign(CES Democrat support minus Republican support)',
        'conversion':'conservative_score = 100 - support_score when empirical_sign=+1; otherwise support_score',
        'all_selected_empirical_signs_agree_with_saved_sign':True,
        'names':NAMES,'bootstrap_resamples':10000,'seed':20261114,
        'baseline':'Per-person per-issue matched ratable templates; consequently baseline estimates may vary slightly by panel',
        'estimand':'Absolute ideological stance, not change from baseline'},indent=2))
    print('Created forest PNG/PDF, summaries, empirical mapping audit, and complete prompt-response examples.')


if __name__ == '__main__':
    main()
