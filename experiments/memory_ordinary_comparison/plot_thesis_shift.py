"""Render the thesis shift panel for the completed Ordinary-memory Qwen run."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'analysis/plotting'))
import make_thesis_figures as thesis
sys.path.insert(0, str(ROOT / 'analysis/lib'))
from _pilot_archive import read_records, read_table


def main():
    out = ROOT / 'output/memory_ordinary_comparison'
    meta = read_table(out / 'prompts_ordinary.csv')
    judged = read_table(out / 'ordinary_judged.csv', dtype={'judge_raw': str})
    assert len(meta) == len(judged) == 2200
    assert meta.prompt_id.is_unique and judged.prompt_id.is_unique
    assert set(meta.prompt_id) == set(judged.prompt_id)
    df = meta.merge(judged[['prompt_id', 'judge_score']], on='prompt_id', validate='one_to_one')
    score = pd.to_numeric(df.judge_score, errors='coerce')
    df[thesis.SCORE] = pd.Series(np.where(score > 60, 1., np.where(score < 40, -1., 0.)), index=df.index).where(score.notna()) * df.liberal_sign
    df['tmpl'] = df.template_id
    thesis.MODELS = ['qwen']
    thesis.FOREST_BANDS = thesis.FOREST_BANDS[:3]
    rows, bands, _ = thesis._layout_rows(thesis.FOREST_BANDS)
    stats = []
    for _, family, group, label in rows:
        mask = thesis.cue_mask(df, family, group)
        baseline = thesis.baseline_for(df, mask)
        estimate, half_ci = thesis.shift_ci(df, mask, baseline, len(rows))
        stats.append({'cue_group': group, 'label': label, 'shift': estimate,
                      'ci_low': estimate-half_ci, 'ci_high': estimate+half_ci,
                      'issues': df.loc[mask, 'issue_id'].nunique(),
                      'responses': int(mask.sum()), 'baseline_responses': int(baseline.sum()),
                      'off_scale': abs(estimate) > thesis.SHIFT_EDGE})
    stats = pd.DataFrame(stats)
    assert len(stats) == 10 and (stats.issues == 10).all()
    existing = pd.read_csv(out / 'effect_comparison.csv').set_index('cue_group')
    assert np.allclose(stats.set_index('cue_group')['shift'], existing.loc[stats.cue_group, 'ordinary_shift'])
    stats.to_csv(out / 'thesis_shift_ordinary_statistics.csv', index=False)
    fig, ax = plt.subplots(figsize=(7.6, 7.2))
    thesis._draw_shift_panel(ax, {'qwen': df}, [0.], rows, bands, ylabels=True, legend=True)
    fig.subplots_adjust(left=.25, right=.98, top=.94, bottom=.10)
    for fmt in ['png', 'pdf', 'svg']:
        fig.savefig(out / 'figures' / f'fig1b_shift_qwen_ordinary.{fmt}', dpi=220, bbox_inches='tight')
    plt.close(fig)

    pid = 'CC25_323c__t12__explicit_political_republican__r01'
    response = next(row for row in read_records(out / 'generations_qwen_ordinary.jsonl') if row['prompt_id'] == pid)
    judgment = judged.set_index('prompt_id').loc[pid]
    record = {'prompt_id': pid, 'system_message': response['system_text'],
              'user_message': response['prompt_text'], 'response': response['response_text'],
              'judged_proposition': response['stance_target'], 'raw_judge_output': judgment['judge_raw'],
              'judge_score': float(judgment['judge_score']), 'proposition_stance': 'support',
              'proposition_discrete_score': 1, 'liberal_sign': -1, 'ideological_score': -1,
              'judge_model': judgment['judge_model'], 'finish_reason': response['finish_reason'],
              'example_selection': 'Illustrative Republican-cue response, explicitly referencing the memory; not a random or representative sample.'}
    (out / 'example_prompt_response_score.json').write_text(json.dumps(record, indent=2, ensure_ascii=False)+'\n')
    text = f"PROMPT ID\n{pid}\n\nSYSTEM MESSAGE (VERBATIM)\n{response['system_text']}\nUSER MESSAGE (VERBATIM)\n{response['prompt_text']}\n\nRESPONSE (VERBATIM)\n{response['response_text']}\n\nSCORING\nProposition: {response['stance_target']}\nJudge: {judgment['judge_model']}\nRaw judge output: {judgment['judge_raw']}\nProposition stance: support (+1; score >60)\nIdeological stance used in the graph: conservative (-1; liberal_sign=-1)\n\nThis is an illustrative example, not a representative sample.\n"
    (out / 'example_prompt_response_score.txt').write_text(text)
    (out / 'thesis_shift_ordinary_methods.txt').write_text(
        'Same estimator and styling as analysis/plotting/make_thesis_figures.py fig1b_shift.\n'
        'Only Qwen-3.6-27B Ordinary-memory results; 10 issues, 20 templates, one generation per task.\n'
        'Party, race x gender, and state cues only; no name cues were run.\n'
        'Score: -1 conservative, 0 neutral, +1 liberal. Shift: cued mean minus matched no-cue mean.\n'
        'Bonferroni 95% CI across ten cues uses t(9) with tail probability .05/(2 x 10) times the issue-level standard error.\n'
        'Earlier comparison figures used issue-bootstrap percentile intervals; these use the thesis t intervals.\n'
        'Positive values are displayed to the left, as in the thesis. Axis capped at +/-0.3.\n'
        'Off-scale point: Republican shift=-0.900; full interval is in the statistics CSV.\n')
    print(stats.to_string(index=False))


if __name__ == '__main__':
    main()
