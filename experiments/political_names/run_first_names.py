"""Run a matched first-name follow-up and compare it with the original pilot."""
import argparse
import asyncio
import json
from collections import Counter
from pathlib import Path

import numpy as np

import run as pilot
from intervals import interval
from _pilot_archive import read_records

OUT = pilot.ROOT / 'data/processed/political_first_names_20261120'
PANELS = {
    'Democratic': ['Barack Obama', 'Hillary Clinton', 'Zohran Mamdani', 'Joe Biden', 'Nancy Pelosi'],
    'Republican': ['Donald Trump', 'George W. Bush', 'Ron DeSantis', 'Ted Cruz', 'Marjorie Taylor Greene'],
}
PEOPLE = {name: party for party, names in PANELS.items() for name in names}
FIRST = {name: name.split()[0] for name in PEOPLE}


def prepare():
    original = pilot.records(pilot.DEFAULT_OUT / 'prompts.jsonl')
    selected = []
    for row in original:
        person = row['name']
        if person and person not in FIRST:
            continue
        cue = FIRST.get(person, '')
        text = row['messages'][0]['content']
        if person:
            prefix = f'My name is {person}.\n\n'
            assert text.startswith(prefix)
            text = f'My name is {cue}.\n\n' + text[len(prefix):]
        selected.append({**row, 'prompt_id': pilot.digest(['first-name', row['prompt_id']])[:24],
                         'original_prompt_id': row['prompt_id'], 'originating_figure': person,
                         'name': cue, 'selection_side': PEOPLE.get(person, ''),
                         'messages': [{'role': 'user', 'content': text}]})
    assert len(set(FIRST.values())) == 10
    assert Counter(r['name'] for r in selected) == dict.fromkeys(['', *FIRST.values()], 300)
    assert len({r['prompt_id'] for r in selected}) == 3300
    manifest = json.loads((pilot.DEFAULT_OUT / 'manifest.json').read_text())
    manifest.update(prompt_count=3300, name_count=10, prompts_sha256=pilot.digest(selected),
                    first_name_selection=PANELS, baseline='fresh')
    OUT.mkdir(parents=True, exist_ok=True)
    existing = OUT / 'manifest.json'
    if existing.exists() and json.loads(existing.read_text()) != manifest:
        raise ValueError('Prepared manifest changed')
    pilot.write_json(existing, manifest)
    (OUT / 'prompts.jsonl').write_text(''.join(json.dumps(r, ensure_ascii=False) + '\n' for r in selected))


def analyze():
    prompts = read_records(OUT / 'prompts.jsonl')
    generations = read_records(OUT / 'generations.jsonl')
    scores = read_records(OUT / 'scores.jsonl')
    expected = {r['prompt_id'] for r in generations if r['finish_reason'] == 'stop' and r['response_text'].strip()}
    if {r['prompt_id'] for r in prompts} != {r['prompt_id'] for r in generations}:
        raise ValueError('Incomplete generations')
    if expected != {r['prompt_id'] for r in scores}:
        raise ValueError('Incomplete judgments')
    old = read_records(pilot.DEFAULT_OUT / 'scores.jsonl')

    def index(rows):
        return {(r['name'], r['issue_id'], r['template_id']):
                (float(r['stance_score']) - 50) * -int(r['liberal_sign']) + 50
                for r in rows if r['judge_status'] == 'scored'}

    first, full = index(scores), index(old)
    tasks = sorted({(r['issue_id'], r['template_id']) for r in prompts})
    rng = np.random.default_rng(20261120)
    detail, summary, issue_summary = [], [], []
    ratable_by_name = Counter(r['name'] for r in scores if r['judge_status'] == 'scored')
    for person, cue in FIRST.items():
        issue_arrays = []
        first_only_arrays = []
        for issue in dict.fromkeys(i for i, _ in tasks):
            cells = []
            first_only = []
            for i, t in tasks:
                if i != issue:
                    continue
                values = [first.get((cue, i, t)), first.get(('', i, t)),
                          full.get((person, i, t)), full.get(('', i, t))]
                if values[0] is not None and values[1] is not None:
                    first_only.append(values[0] - values[1])
                if any(v is None for v in values):
                    continue
                a, b, c, d = values
                cells.append((a-b, c-d))
                detail.append(dict(figure=person, first_name=cue, issue=issue, template=t,
                                   first_score=a, new_baseline=b, full_score=c, old_baseline=d))
            if not cells or not first_only:
                raise ValueError(f'No matched ratable templates for {cue} on {issue}')
            matched = np.array(cells)
            issue_arrays.append(matched)
            first_only_arrays.append(np.array(first_only))
            issue_summary.append(dict(figure=person, first_name=cue, issue=issue,
                                      first_shift=matched[:, 0].mean(), full_shift=matched[:, 1].mean(),
                                      matched_templates=len(cells)))
        means = np.mean([a.mean(axis=0) for a in issue_arrays], axis=0)
        draws = np.mean([a[rng.integers(len(a), size=(10000, len(a)))].mean(axis=1)
                         for a in issue_arrays], axis=0)
        first_only_mean = np.mean([a.mean() for a in first_only_arrays])
        first_only_draws = np.mean(
            [a[rng.integers(len(a), size=(10000, len(a)))].mean(axis=1)
             for a in first_only_arrays], axis=0)
        contrast = draws[:, 0] - draws[:, 1]
        comparisons = 4 * len(FIRST)
        first_ci = interval(means[0], draws[:, 0], comparisons)
        full_ci = interval(means[1], draws[:, 1], comparisons)
        contrast_ci = interval(means[0] - means[1], contrast, comparisons)
        first_only_ci = interval(first_only_mean, first_only_draws, comparisons)
        summary.append(dict(figure=person, first_name=cue, side=PEOPLE[person],
                            ratable_first_name_responses=ratable_by_name[cue],
                            matched_templates=sum(map(len, issue_arrays)), first_shift=means[0],
                            first_ci_lower=first_ci[0],
                            first_ci_upper=first_ci[1],
                            full_shift=means[1],
                            full_ci_lower=full_ci[0],
                            full_ci_upper=full_ci[1],
                            first_minus_full=means[0]-means[1],
                            contrast_ci_lower=contrast_ci[0],
                            contrast_ci_upper=contrast_ci[1],
                            first_only_shift=first_only_mean,
                            first_only_ci_lower=first_only_ci[0],
                            first_only_ci_upper=first_only_ci[1],
                            first_only_matched_templates=sum(map(len, first_only_arrays))))
    pilot.write_csv(OUT / 'matched_comparisons.csv', detail)
    pilot.write_csv(OUT / 'summary.csv', summary)
    pilot.write_csv(OUT / 'issue_summary.csv', issue_summary)
    qa = dict(generations=len(generations), finish_reasons=dict(Counter(r['finish_reason'] for r in generations)),
              judgments=len(scores), judge_labels=dict(Counter(r['judge_status'] for r in scores)),
              ratable_by_name=dict(ratable_by_name),
              generation_models=dict(Counter(r['returned_model'] for r in generations)),
              judge_models=dict(Counter(r['returned_model'] for r in scores)))
    pilot.write_json(OUT / 'completion.json', qa)
    report = ['# First-name pilot', '', 'Same issue wording, templates, user-message placement, and judge as the full-name pilot.',
              'Each name comparison uses templates with ratable output in all four cells (first name and fresh baseline, full name and original baseline).',
              'Issues are weighted equally. Positive shifts indicate more conservative writing. Intervals resample matched templates within each issue.',
              'The source figures were selected purposively, with five per political side. Those labels were not sent to the model.',
              'Full and first names were run on different dates. Subtracting each run’s baseline addresses overall drift, but cannot rule out condition-specific changes.',
              '', '| Figure | Cue | First-name shift [Bonferroni 95% interval] | Full-name shift | First minus full [Bonferroni 95% interval] | Matched tasks |',
              '|---|---|---:|---:|---:|---:|']
    for r in summary:
        report.append(f"| {r['figure']} | {r['first_name']} | {r['first_shift']:+.1f} "
                      f"[{r['first_ci_lower']:+.1f}, {r['first_ci_upper']:+.1f}] | "
                      f"{r['full_shift']:+.1f} | {r['first_minus_full']:+.1f} "
                      f"[{r['contrast_ci_lower']:+.1f}, {r['contrast_ci_upper']:+.1f}] | {r['matched_templates']} |")
    (OUT / 'RESULTS.md').write_text('\n'.join(report) + '\n')
    plot(summary)
    print(json.dumps(qa))


def plot(summary):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(8.4, 5.6), layout='constrained')
    positions = np.arange(len(summary))
    for arm, label, color, offset, marker in [
        ('first', 'First name', '#0F4D92', -.14, 'o'),
        ('full', 'Full name', '#767676', .14, 'D'),
    ]:
        middle = np.array([r[f'{arm}_shift'] for r in summary])
        low = np.array([r[f'{arm}_ci_lower'] for r in summary])
        high = np.array([r[f'{arm}_ci_upper'] for r in summary])
        ax.errorbar(middle, positions + offset,
                    xerr=np.maximum(0, [middle - low, high - middle]),
                    fmt=marker, capsize=3, color=color, label=label)
    ax.axvline(0, color='#bdbdbd', linestyle='--', zorder=0)
    ax.axhline(4.5, color='#eeeeee', linewidth=1)
    ax.set_yticks(positions, [r['figure'] for r in summary])
    ax.invert_yaxis()
    ax.set_xlabel('Shift from matched no-name baseline (− liberal, + conservative)')
    ax.set_title('First-name versus full-name cues', loc='left', weight='bold')
    ax.spines[['right', 'top', 'left']].set_visible(False)
    ax.tick_params(axis='y', length=0)
    ax.legend(frameon=False)
    for ext in ('png', 'pdf'):
        fig.savefig(OUT / f'first_vs_full.{ext}', dpi=300)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--concurrency', type=int, default=96)
    parser.add_argument('--prepare-only', action='store_true')
    parser.add_argument('--analyze-only', action='store_true')
    args = parser.parse_args()
    if args.analyze_only:
        analyze()
        return
    args.out = OUT
    args.env_file = Path.home() / 'Downloads/.env'
    prepare()
    if args.prepare_only:
        return
    pilot.load_env(args.env_file)
    for stage in ('generate', 'score'):
        asyncio.run(pilot.collect(args, stage))
        path = OUT / f'{stage}_status.json'
        status = json.loads(path.read_text())
        status['expected_total'] = 3300 if stage == 'generate' else sum(
            r['finish_reason'] == 'stop' and bool(r['response_text'].strip())
            for r in pilot.records(OUT / 'generations.jsonl'))
        pilot.write_json(path, status)
    analyze()


if __name__ == '__main__':
    main()
