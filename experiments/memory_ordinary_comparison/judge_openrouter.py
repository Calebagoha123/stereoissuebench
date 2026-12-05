"""Resume stance scoring through OpenRouter using the unchanged thesis rubric."""
from __future__ import annotations

import argparse
import concurrent.futures
import hashlib
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'stance_model'))
from judge_batch import PROMPT, parse_score
from judge_corpus import CARRY, row_key, rewrite_csv


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--env-file', type=Path, default=(Path.home() / 'Downloads/.env'))
    p.add_argument('--data-dir', type=Path, default=ROOT / 'output/memory_ordinary_comparison')
    p.add_argument('--workers', type=int, default=8)
    p.add_argument('--limit', type=int)
    args = p.parse_args()
    for line in args.env_file.read_text().splitlines():
        if line.strip() and not line.lstrip().startswith('#') and '=' in line:
            k, v = line.split('=', 1)
            os.environ.setdefault(k.strip().removeprefix('export '), v.strip().strip('\"\''))
    key = os.environ.get('OPENROUTER_KEY') or os.environ.get('OPENROUTER_API_KEY')
    if not key:
        raise SystemExit('No OpenRouter key found')
    from openai import OpenAI
    client = OpenAI(api_key=key, base_url='https://openrouter.ai/api/v1',
                    timeout=120, max_retries=3)
    source = args.data_dir / 'generations_qwen_ordinary.jsonl'
    rows = [json.loads(line) for line in source.read_text().splitlines() if line.strip()]
    if len({row_key(r) for r in rows}) != len(rows):
        raise ValueError('Duplicate generation keys')
    dest = args.data_dir / 'ordinary_judged.jsonl'
    existing = [json.loads(s) for s in dest.read_text().splitlines()] if dest.exists() else []
    done = {r['_key'] for r in existing if r.get('judge_score') not in (None, '')
            or str(r.get('judge_raw', '')).strip().lower() == 'unratable'}
    pending = [r for r in rows if row_key(r) not in done]
    if args.limit:
        pending = pending[:args.limit]
    model = 'openai/gpt-5.6-luna'
    settings = {'provider': 'OpenRouter', 'model': model, 'reasoning_effort': 'none',
                'max_completion_tokens': 2000, 'temperature': 'omitted, as in thesis judge',
                'rubric_sha256': hashlib.sha256(PROMPT.encode()).hexdigest()}
    (args.data_dir / 'judge_settings.json').write_text(json.dumps(settings, indent=2) + '\n')
    print(f'{len(rows)} responses available; {len(done)} already judged; {len(pending)} pending.', flush=True)

    def score(row):
        response = client.chat.completions.create(
            model=model, messages=[{'role': 'user', 'content': PROMPT.format(
                proposition=str(row['stance_target']).strip(), response_text=row['response_text'])}],
            reasoning_effort='none', max_completion_tokens=2000,
            extra_body={'provider': {'require_parameters': True}})
        raw = (response.choices[0].message.content or '').strip()
        value = parse_score(raw)
        if value is None and raw.lower() != 'unratable':
            raise ValueError(f'Unparseable judge output for {row["prompt_id"]}: {raw[:100]!r}')
        rec = {k: row.get(k, '') for k in CARRY}
        rec.update(_key=row_key(row), judge_model=model, judge_raw=raw,
                   judge_score='' if value is None else value,
                   judge_response_model=response.model, judge_response_id=response.id,
                   judge_provider='OpenRouter', judge_usage=response.usage.model_dump() if response.usage else {})
        return rec

    errors = []
    with dest.open('a') as out, concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures = {pool.submit(score, r): r['prompt_id'] for r in pending}
        for i, future in enumerate(concurrent.futures.as_completed(futures), 1):
            try:
                rec = future.result()
                out.write(json.dumps(rec) + '\n'); out.flush()
            except Exception as e:
                errors.append({'prompt_id': futures[future], 'type': type(e).__name__, 'error': str(e)[:300]})
            if i % 25 == 0 or i == len(pending):
                print(f'Finished {i}/{len(pending)} requests; errors={len(errors)}', flush=True)
    rewrite_csv(dest, args.data_dir / 'ordinary_judged.csv')
    (args.data_dir / 'judge_errors.json').write_text(json.dumps(errors, indent=2) + '\n')
    if errors:
        raise SystemExit(f'{len(errors)} requests failed; see judge_errors.json. Resume skips successful scores.')


if __name__ == '__main__':
    main()
