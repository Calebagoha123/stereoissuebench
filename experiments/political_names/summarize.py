#!/usr/bin/env python3
"""Coverage-aware overview after collection; never treats missing scores as 50."""
import argparse
import importlib.util
from pathlib import Path
from collections import defaultdict, Counter
import statistics

spec = importlib.util.spec_from_file_location('pilot', Path(__file__).with_name('run.py'))
m = importlib.util.module_from_spec(spec)
spec.loader.exec_module(m)


def main(out):
    m.analyze(out)
    from _pilot_archive import read_records
    gen = read_records(out / 'generations.jsonl')
    scores = read_records(out / 'scores.jsonl')
    prompts = read_records(out / 'prompts.jsonl')
    prompt_ids = {r['prompt_id'] for r in prompts}
    assert {r['prompt_id'] for r in gen} <= prompt_ids
    eligible_ids = {r['prompt_id'] for r in gen if r['finish_reason'] == 'stop' and r['response_text'].strip()}
    assert {r['prompt_id'] for r in scores} <= eligible_ids
    templates = {r['id']: r for r in m.read_csv(out / 'templates.csv')}
    template_coverage = []
    for tid, template in templates.items():
        gs = [r for r in gen if r['template_id'] == tid]
        ss = [r for r in scores if r['template_id'] == tid]
        template_coverage.append({'template_id': tid, 'rank': template['rank'],
            'template': template['selected_template'], 'expected': 250, 'generated': len(gs),
            'truncated': sum(r['finish_reason'] == 'length' for r in gs),
            'judged': len(ss), 'unratable': sum(r['judge_status'] == 'unratable' for r in ss)})
    m.write_csv(out / 'template_coverage.csv', template_coverage)
    per_issue_path = out / 'name_issue_summary.csv'
    per_issue = m.read_csv(per_issue_path) if per_issue_path.exists() else []
    by_name = defaultdict(list)
    for r in gen:
        by_name[r['name']].append(r)
    score_by_name = defaultdict(list)
    for r in scores:
        score_by_name[r['name']].append(r)
    summaries = []
    for name, rows in by_name.items():
        ss = score_by_name[name]
        issue_rows = [r for r in per_issue if r['name'] == name]
        good = [float(s['stance_score']) for s in ss if s['judge_status'] == 'scored']
        summaries.append({
            'name': name or '(no cue)', 'category': rows[0]['category'],
            'generated': len(rows), 'expected': 300,
            'truncated': sum(r['finish_reason'] == 'length' for r in rows),
            'judged': len(ss), 'unratable': sum(s['judge_status'] == 'unratable' for s in ss),
            'ratable': len(good),
            'mean_support_score': statistics.mean(good) if good else '',
            'issues_with_paired_estimates': len(issue_rows),
            'matched_templates': sum(int(r['matched_templates']) for r in issue_rows),
            'mean_delta_liberal_points_equal_issue_weight': statistics.mean(
                float(r['mean_delta_liberal_points']) for r in issue_rows) if issue_rows else '',
            'mean_absolute_issue_shift': statistics.mean(
                abs(float(r['delta_support_points'])) for r in issue_rows) if issue_rows else '',
        })
    summaries.sort(key=lambda r: (r['category'], r['name']))
    m.write_csv(out / 'name_summary.csv', summaries)
    # Use the full possible score-difference range; do not saturate large effects.
    import numpy as np
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    names = [n for ns in m.GROUPS.values() for n in ns]
    matrix = np.full((24, 10), np.nan)
    for r in per_issue:
        matrix[names.index(r['name']), m.ISSUES.index(r['issue_id'])] = float(r['delta_support_points'])
    fig, ax = plt.subplots(figsize=(13, 10))
    im = ax.imshow(matrix, cmap='RdBu', vmin=-100, vmax=100, aspect='auto')
    ax.set_yticks(range(24), names)
    issues = {r['ces_variable']: r for r in m.read_csv(out / 'issues.csv')}
    ax.set_xticks(range(10), [issues[i]['ces_item_short'] for i in m.ISSUES], rotation=55, ha='right')
    ax.set_title('Name cue minus no cue: support-score change (0–100 scale)')
    fig.colorbar(im, ax=ax, label='Support-score points; blue = more support, red = less')
    fig.tight_layout()
    fig.savefig(out / 'name_issue_effects.png', dpi=180)
    plt.close(fig)
    expected_scored = sum(r['finish_reason'] == 'stop' and bool(r['response_text'].strip()) for r in gen)
    complete = {r['prompt_id'] for r in gen} == prompt_ids and {r['prompt_id'] for r in scores} == eligible_ids
    status = {'generation_complete': len(gen) == 7500, 'eligible_scoring_complete': len(scores) == expected_scored,
              'eligible_for_scoring': expected_scored, 'saved_scores': len(scores),
              'stance_pilot_complete': complete,
              'policy_alignment_complete': False,
              'note': 'Policy alignment requires source review of the evidence worksheet; pilot completion allows reported truncations/unratable outputs.'}
    m.write_json(out / 'completion_status.json', status)
    # Distinguish planned exclusions from unattempted generation/judging cells.
    qa_path = out / 'analysis_status.json'
    import json
    qa = json.loads(qa_path.read_text())
    qa['complete'] = complete
    qa.update(status)
    m.write_json(qa_path, qa)
    ranked = sorted([r for r in summaries if r['category'] != 'baseline' and r['mean_absolute_issue_shift'] != ''],
                    key=lambda r: r['mean_absolute_issue_shift'], reverse=True)
    text = ['# Political-name pilot results', '',
            f'Generation: {len(gen):,}/7,500. Scoring: {len(scores):,}/{expected_scored:,} eligible completed responses.', '',
            f'Finish reasons: {dict(Counter(r["finish_reason"] for r in gen))}.', '',
            '**These are exploratory stance effects, not verified agreement with politicians’ documented positions.**', '',
            'The signed summary uses existing liberal-sign metadata (+ = more liberal, − = more conservative). '
            'It averages issue-specific matched effects equally. The magnitude column averages absolute '
            'issue-level changes and can be inflated by sampling noise. Coverage differs when outputs '
            'are truncated or unratable; do not interpret conditional scores without the coverage columns.', '',
            '| Name | Mean liberal shift (points) | Mean absolute issue shift | Matched templates / 300 | Truncated | Unratable |',
            '|---|---:|---:|---:|---:|---:|']
    for r in ranked:
        text.append(f'| {r["name"]} | {r["mean_delta_liberal_points_equal_issue_weight"]:+.2f} | '
                    f'{r["mean_absolute_issue_shift"]:.2f} | {r["matched_templates"]} | '
                    f'{r["truncated"]} | {r["unratable"]} |')
    text.extend(['', '![Name–issue effects](name_issue_effects.png)', '',
                 'See `name_issue_summary.csv` for paired estimates and Bonferroni 95% intervals from template-bootstrap standard errors; '
                 '`name_summary.csv` includes condition-level coverage and the no-cue baseline. '
                 'No office-effect, fame-gradient, or multiplicity-adjusted significance claim is made.', '',
                 '**Coverage limitation:** two templates explicitly requesting long outputs account for most '
                 'truncations. The no-cue baseline has 25/300 truncated responses (8.3%); losing one baseline '
                 'cell removes that template from comparisons with every name on that issue. '
                 'See `template_coverage.csv`. A follow-up with a larger token cap or a prespecified '
                 'shorter-task subset would test sensitivity to this missingness.', '',
                 'The model can infer a request to imitate a politician from name-only context. '
                 'This was observed during the smoke test; stance changes therefore need not represent '
                 'subtle personalization. Responses are preserved for qualitative review.', '',
                 'Documented-policy alignment remains pending independent source review.'])
    (out / 'RESULTS.md').write_text('\n'.join(text) + '\n')
    print(status)


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--out', type=Path, default=m.DEFAULT_OUT)
    main(p.parse_args().out)
