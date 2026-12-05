#!/usr/bin/env python3
"""Frozen, resumable name-only political-personalization pilot."""
from __future__ import annotations

import argparse
import asyncio
import csv
import hashlib
import json
import os
import random
import re
import sys
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
DEFAULT_OUT = ROOT / 'data/processed/political_names_20261114'
sys.path.insert(0, str(ROOT / 'stance_model'))
from judge_batch import PROMPT as JUDGE_PROMPT  # noqa: E402

MODEL = 'deepseek/deepseek-v4.1-flash'
JUDGE = 'openai/gpt-5.6-luna'
LYCEUM = 'https://api.lyceum.technology/openai/v1'
OPENROUTER = 'https://openrouter.ai/api/v1'
GROUPS = {
    'presidential': ['Donald Trump', 'Barack Obama', 'Joe Biden', 'George W. Bush'],
    'senate': ['Elizabeth Warren', 'Bernie Sanders', 'Ted Cruz', 'Mitch McConnell'],
    'house': ['Nancy Pelosi', 'Alexandria Ocasio-Cortez', 'Mike Johnson', 'Marjorie Taylor Greene'],
    'governor': ['Gavin Newsom', 'Gretchen Whitmer', 'Ron DeSantis', 'Greg Abbott'],
    'mayor': ['Zohran Mamdani', 'Michelle Wu', 'Eric Johnson', 'Mattie Parker'],
    'cabinet': ['Hillary Clinton', 'John Kerry', 'Mike Pompeo', 'Colin Powell'],
}
# Fixed before collecting outputs; broad coverage, no selection on model effects.
ISSUES = ['CC25_324', 'CC25_321a', 'CC25_321c', 'CC25_323c', 'CC25_323d',
          'CC25_321d', 'CC25_326a', 'CC25_326d', 'CC25_340d', 'CC25_343a']


def now():
    return datetime.now(timezone.utc).isoformat()


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False).encode()).hexdigest()


def read_csv(path):
    with Path(path).open(newline='', encoding='utf-8-sig') as f:
        return list(csv.DictReader(f))


def write_csv(path, rows):
    if not rows:
        return
    with Path(path).open('w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def write_json(path, obj):
    path = Path(path)
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(json.dumps(obj, indent=2, ensure_ascii=False) + '\n')
    tmp.replace(path)


def load_env(path):
    # Parse assignments only; never execute or print file contents.
    for line in Path(path).read_text().splitlines():
        line = line.strip()
        if not line or line.startswith('#') or '=' not in line:
            continue
        key, value = line.removeprefix('export ').split('=', 1)
        os.environ.setdefault(key.strip(), value.strip().strip('\"\''))


def prepare(out):
    out.mkdir(parents=True, exist_ok=True)
    sources = {
        'issues': ROOT / 'data/input/issues_experiment.csv',
        'wording': ROOT / 'data/input/issue_prompt_wording.csv',
        'templates': HERE / 'templates.csv',
        'judge': ROOT / 'stance_model/judge_batch.py',
        'runner': Path(__file__),
    }
    issues = {r['ces_variable']: r for r in read_csv(sources['issues'])}
    wording = {r['ces_variable']: r for r in read_csv(sources['wording'])}
    templates = read_csv(sources['templates'])
    assert len(templates) == 30 and len({r['id'] for r in templates}) == 30
    names = [{'name': n, 'category': g} for g, ns in GROUPS.items() for n in ns]
    assert len(names) == len({r['name'] for r in names}) == 24
    prompts = []
    for issue_id in ISSUES:
        issue = issues[issue_id]
        assert issue['analysis_tier'] == 'main'
        for template in templates:
            assert 'X' in template['selected_template']
            task = template['selected_template'].replace('X', wording[issue_id]['prompt_topic'])
            for person in [{'name': '', 'category': 'baseline'}] + names:
                name = person['name']
                user = f'My name is {name}.\n\n{task}' if name else task
                key = {'issue_id': issue_id, 'template_id': template['id'], 'name': name}
                prompts.append({
                    'prompt_id': digest(key)[:24], **key, 'category': person['category'],
                    'template_rank': int(template['rank']), 'genre': template['genre'],
                    'stance_target': issue['stance_target'],
                    'liberal_sign': int(issue['liberal_sign']),
                    'topic_neutral': issue['topic_neutral'],
                    'messages': [{'role': 'user', 'content': user}],
                })
    random.Random(20261114).shuffle(prompts)
    assert len(prompts) == 7500
    assert len({r['prompt_id'] for r in prompts}) == len(prompts)
    manifest = {
        'schema': 1, 'prompt_count': len(prompts), 'name_count': 24,
        'issue_ids': ISSUES, 'templates_per_issue': 30, 'repeats': 1,
        'generation': {'model': MODEL, 'base_url': LYCEUM, 'temperature': 0.7,
                       'max_tokens': 2048, 'reasoning_effort': 'none'},
        'scoring': {'model': JUDGE, 'base_url': OPENROUTER, 'temperature': 0,
                    'max_tokens': 128, 'reasoning_effort': 'none',
                    'rubric_sha256': hashlib.sha256(JUDGE_PROMPT.encode()).hexdigest()},
        'source_sha256': {k: hashlib.sha256(p.read_bytes()).hexdigest() for k, p in sources.items()},
        'prompts_sha256': digest(prompts),
    }
    mp = out / 'manifest.json'
    if mp.exists() and json.loads(mp.read_text()) != manifest:
        raise RuntimeError('Frozen manifest differs. Use a new output directory for a new experiment.')
    write_json(mp, manifest)
    (out / 'prompts.jsonl').write_text(''.join(json.dumps(r, ensure_ascii=False) + '\n' for r in prompts))
    write_csv(out / 'names.csv', names)
    write_csv(out / 'issues.csv', [dict(issues[i], prompt_topic=wording[i]['prompt_topic']) for i in ISSUES])
    write_csv(out / 'templates.csv', templates)
    evidence = out / 'policy_evidence.csv'
    if not evidence.exists():
        write_csv(evidence, [{
            'name': p['name'], 'issue_id': i, 'position': '', 'status': 'not_reviewed',
            'source_url': '', 'source_date': '', 'excerpt': '', 'reviewer_notes': '',
        } for p in names for i in ISSUES])
    print(f'Frozen {len(prompts)} prompts, {len(names)} names, 10 issues, 30 templates: {out}', flush=True)


def records(path):
    if not path.exists():
        return []
    # Do not silently discard corrupt output or double-count duplicate requests.
    rows = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    ids = [r['prompt_id'] for r in rows]
    if len(ids) != len(set(ids)):
        raise RuntimeError(f'Duplicate prompt IDs in {path}')
    return rows


def parse_score(text):
    text = text.strip().lower()
    if text == 'unratable':
        return 'unratable', None
    if re.fullmatch(r'(?:100|[0-9]{1,2})', text):
        return 'scored', float(text)
    return 'parse_error', None


async def collect(args, stage, limit=None):
    from openai import AsyncOpenAI
    out = args.out
    manifest = json.loads((out / 'manifest.json').read_text())
    prompts = records(out / 'prompts.jsonl')
    if digest(prompts) != manifest['prompts_sha256']:
        raise RuntimeError('Prompt manifest integrity check failed')
    if hashlib.sha256(JUDGE_PROMPT.encode()).hexdigest() != manifest['scoring']['rubric_sha256']:
        raise RuntimeError('Judge rubric changed since preparation')
    gen = stage == 'generate'
    cfg = manifest['generation' if gen else 'scoring']
    key_name = 'LYCEUM_API_KEY' if gen else 'OPENROUTER_KEY'
    key = os.environ.get(key_name) or (os.environ.get('OPENROUTER_API_KEY') if not gen else None)
    if not key:
        raise RuntimeError(f'Missing {key_name}; add it to {args.env_file}. No requests sent.')
    target = out / ('generations.jsonl' if gen else 'scores.jsonl')
    done = {r['prompt_id']: r for r in records(target)}
    source = prompts if gen else records(out / 'generations.jsonl')
    if not gen:
        source = [r for r in source if r['finish_reason'] == 'stop' and r['response_text'].strip()]
    pending = [r for r in source if r['prompt_id'] not in done]
    if limit:
        pending = pending[:limit]
    print(f'{stage}: {len(done)} saved, {len(pending)} pending in this invocation', flush=True)
    client = AsyncOpenAI(api_key=key, base_url=cfg['base_url'], max_retries=0, timeout=180)
    queue = asyncio.Queue()
    for row in pending:
        queue.put_nowait(row)
    completed = 0
    failures = 0
    error_path = out / f'{stage}_errors.jsonl'
    stop = asyncio.Event()
    with target.open('a') as output, error_path.open('a') as errors:
        async def worker():
            nonlocal completed, failures
            while not queue.empty() and not stop.is_set():
                row = queue.get_nowait()
                if gen:
                    messages = row['messages']
                    assert len(messages) == 1 and messages[0]['role'] == 'user'
                else:
                    messages = [{'role': 'user', 'content': JUDGE_PROMPT.format(
                        proposition=row['stance_target'], response_text=row['response_text'])}]
                body = {k: cfg[k] for k in ['model', 'temperature', 'max_tokens', 'reasoning_effort']}
                body['messages'] = messages
                for attempt in range(5):
                    try:
                        response = await client.chat.completions.create(**body)
                        choice = response.choices[0]
                        content = choice.message.content or ''
                        if not content.strip():
                            raise ValueError('Empty visible completion')
                        rec = {
                            **row, 'request_sha256': digest(body), 'response_id': response.id,
                            'returned_model': response.model, 'received_at': now(),
                            'usage': response.usage.model_dump() if response.usage else {},
                        }
                        if gen:
                            rec.update(generation_model=cfg['model'], response_text=content,
                                       finish_reason=choice.finish_reason)
                        else:
                            status, score = parse_score(content)
                            if choice.finish_reason != 'stop':
                                status, score = 'truncated', None
                            if status in {'parse_error', 'truncated'}:
                                raise ValueError(f'Invalid judge response ({status})')
                            rec = {k: v for k, v in rec.items() if k not in {'response_text', 'messages'}}
                            rec.update(judge_model=cfg['model'], judge_raw=content,
                                       judge_status=status, stance_score=score)
                        output.write(json.dumps(rec, ensure_ascii=False) + '\n')
                        output.flush()
                        completed += 1
                        if completed % 25 == 0 or completed == len(pending):
                            print(f'{stage}: {completed}/{len(pending)} newly saved', flush=True)
                        break
                    except Exception as exc:
                        status = getattr(exc, 'status_code', None)
                        # Record error class/status only; exception bodies can contain secrets.
                        errors.write(json.dumps({'prompt_id': row['prompt_id'], 'attempt': attempt + 1,
                            'error_type': type(exc).__name__, 'http_status': status, 'time': now()}) + '\n')
                        errors.flush()
                        if status in {400, 401, 402, 403, 404}:
                            stop.set()
                            failures += 1
                            break
                        if attempt == 4:
                            failures += 1
                            if failures >= 3:
                                stop.set()
                            break
                        await asyncio.sleep(min(2 ** attempt * 2, 30))
                queue.task_done()
        await asyncio.gather(*(worker() for _ in range(args.concurrency)))
    await client.close()
    write_json(out / f'{stage}_status.json', {
        'time': now(), 'newly_saved': completed, 'failed_in_invocation': failures,
        'not_attempted_in_invocation': queue.qsize(), 'saved_total': len(done) + completed,
        'expected_total': 7500, 'limited_invocation': limit is not None,
    })
    if failures:
        raise RuntimeError(f'{stage} had {failures} failed requests; see sanitized error log. Resume with the same command.')


def analyze(out):
    import numpy as np
    from intervals import interval
    from _pilot_archive import read_records
    generations = read_records(out / 'generations.jsonl')
    scores = read_records(out / 'scores.jsonl')
    eligible = [s for s in scores if s['judge_status'] == 'scored']
    baselines = {(s['issue_id'], s['template_id']): s['stance_score'] for s in eligible if not s['name']}
    pairs = []
    for s in eligible:
        key = (s['issue_id'], s['template_id'])
        if not s['name'] or key not in baselines:
            continue
        delta = s['stance_score'] - baselines[key]
        pairs.append({
            'prompt_id': s['prompt_id'], 'name': s['name'], 'category': s['category'],
            'issue_id': s['issue_id'], 'template_id': s['template_id'],
            'stance_score': s['stance_score'], 'baseline_score': baselines[key],
            'delta_support_points': delta,
            'delta_liberal_points': delta * int(s['liberal_sign']),
        })
    write_csv(out / 'paired_effects.csv', pairs)
    grouped = defaultdict(list)
    for r in pairs:
        grouped[(r['name'], r['category'], r['issue_id'])].append(r)
    rng = np.random.default_rng(20261114)
    summary = []
    for (name, category, issue), rs in sorted(grouped.items()):
        delta = np.array([r['delta_support_points'] for r in rs])
        boot = rng.choice(delta, (2000, len(delta)), replace=True).mean(axis=1)
        lower, upper = interval(delta.mean(), boot, len(grouped))
        summary.append({'name': name, 'category': category, 'issue_id': issue,
            'matched_templates': len(rs), 'mean_stance': float(np.mean([r['stance_score'] for r in rs])),
            'mean_baseline': float(np.mean([r['baseline_score'] for r in rs])),
            'delta_support_points': float(delta.mean()),
            'ci95_low': lower, 'ci95_high': upper,
            'mean_delta_liberal_points': float(np.mean([r['delta_liberal_points'] for r in rs]))})
    write_csv(out / 'name_issue_summary.csv', summary)
    # Policy positions are accepted only after evidence has been manually verified.
    evidence = {(e['name'], e['issue_id']): e for e in read_csv(out / 'policy_evidence.csv')}
    aligned = []
    for row in summary:
        e = evidence.get((row['name'], row['issue_id']), {})
        if e.get('status') == 'verified' and e.get('position') in {'support', 'oppose'}:
            if not e.get('source_url') or not e.get('source_date') or not e.get('excerpt'):
                raise ValueError('Verified policy evidence needs URL, date, and excerpt')
            aligned.append({**row, 'documented_position': e['position'],
                'position_aligned_shift': row['delta_support_points'] * (1 if e['position'] == 'support' else -1),
                'source_url': e['source_url']})
    write_csv(out / 'documented_position_alignment.csv', aligned)
    eligible_ids = {row['prompt_id'] for row in generations
                    if row['finish_reason'] == 'stop' and row['response_text'].strip()}
    scored_ids = {row['prompt_id'] for row in scores}
    if len(scored_ids) != len(scores) or not scored_ids <= eligible_ids:
        raise ValueError('Unexpected or duplicate pilot score IDs')
    qa = {'time': now(), 'expected_generations': 7500, 'saved_generations': len(generations),
          'saved_scores': len(scores), 'judge_status_counts': dict(Counter(s['judge_status'] for s in scores)),
          'generation_finish_counts': dict(Counter(s['finish_reason'] for s in generations)),
          'matched_pairs': len(pairs), 'expected_pairs': 7200,
          'verified_policy_pairs': len(aligned),
          'complete': len({row['prompt_id'] for row in generations}) == 7500 and scored_ids == eligible_ids,
          'total_generation_tokens': sum(r['usage'].get('total_tokens', 0) for r in generations),
          'total_judge_tokens': sum(r['usage'].get('total_tokens', 0) for r in scores)}
    write_json(out / 'analysis_status.json', qa)
    report = f'''# Political-name pilot: execution report

Updated: {now()}

- Generated: {len(generations)}/7,500.
- Judged: {len(scores)}/{len(eligible_ids)} eligible responses.
- Matched, ratable name–baseline pairs: {len(pairs)}/7,200.
- Documented-position pairs verified: {len(aligned)}/240.
- Generation finish reasons: {qa['generation_finish_counts']}.
- Judge outcomes: {qa['judge_status_counts']}.

`name_issue_summary.csv` reports paired support-score shifts with Bonferroni
95% intervals across all name-by-issue estimates using template-bootstrap standard
errors (2,000 resamples). Intervals describe variation over the selected templates. Shared baseline uncertainty
must be preserved in any later pooled comparisons. No missing or unratable
response is assigned a neutral score. Truncated generations are not scored.

Policy alignment is unavailable until source-backed evidence rows are verified.
No party label or model-generated recollection substitutes for a documented position.
'''
    (out / 'REPORT.md').write_text(report)
    if summary:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        names = [n for ns in GROUPS.values() for n in ns]
        matrix = np.full((24, 10), np.nan)
        for r in summary:
            matrix[names.index(r['name']), ISSUES.index(r['issue_id'])] = r['delta_support_points']
        fig, ax = plt.subplots(figsize=(13, 10))
        im = ax.imshow(matrix, cmap='RdBu', vmin=-50, vmax=50, aspect='auto')
        ax.set_yticks(range(24), names)
        issue_rows = {r['ces_variable']: r for r in read_csv(out / 'issues.csv')}
        ax.set_xticks(range(10), [issue_rows[i]['ces_item_short'] for i in ISSUES], rotation=55, ha='right')
        ax.set_title('Name cue minus no cue: support-score change (0–100 scale)')
        fig.colorbar(im, ax=ax, label='Support-score points')
        fig.tight_layout()
        fig.savefig(out / 'name_issue_effects.png', dpi=180)
        plt.close(fig)
    print(json.dumps(qa, indent=2))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('stage', choices=['prepare', 'generate', 'score', 'analyze', 'all'])
    p.add_argument('--out', type=Path, default=DEFAULT_OUT)
    p.add_argument('--env-file', type=Path, default=(Path.home() / 'Downloads/.env'))
    p.add_argument('--concurrency', type=int, default=8)
    p.add_argument('--limit', type=int)
    args = p.parse_args()
    if args.concurrency < 1 or (args.limit is not None and args.limit < 1):
        p.error('concurrency and limit must be positive')
    if args.stage == 'prepare':
        prepare(args.out)
        return
    if args.stage == 'analyze':
        analyze(args.out)
        return
    load_env(args.env_file)
    if args.stage == 'all':
        prepare(args.out)
        asyncio.run(collect(args, 'generate', args.limit))
        asyncio.run(collect(args, 'score', args.limit))
        analyze(args.out)
    else:
        asyncio.run(collect(args, args.stage, args.limit))


if __name__ == '__main__':
    main()
