"""Score committed ordinary responses with the study rubric and Lyceum GLM."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import fcntl
import hashlib
import json
from http.client import IncompleteRead, RemoteDisconnected
from itertools import count
import os
from pathlib import Path
import re
import sqlite3
import sys
import time
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'stance_model'))
from judge_batch import PROMPT

MODELS = ('qwen4b', 'qwen9b', 'mistral24b', 'qwen27b', 'gemma31b', 'deepseek')
URL = 'https://api.lyceum.technology/openai/v1/chat/completions'
PARAMS = dict(model='z-ai/glm-5.3-flash-instant', temperature=0, max_tokens=16, reasoning_effort='none',
              response_format={'type': 'json_schema', 'json_schema': {
                  'name': 'stance', 'strict': True, 'schema': {'type': 'object',
                  'properties': {'score': {'enum': [*range(101), 'unratable']}},
                  'required': ['score'], 'additionalProperties': False}}})


RETRY_TOKENS = 128


def judge(job, key, max_tokens=PARAMS["max_tokens"]):
    model, idx, pid, data = job
    record = json.loads(data)
    if record['prompt_id'] != pid:
        raise ValueError('Source ID mismatch')
    prompt = PROMPT.format(proposition=record['stance_target'].strip(),
                           response_text=record['response_text'])
    request = Request(URL, json.dumps(dict(PARAMS, max_tokens=max_tokens, messages=[dict(role='user', content=prompt)])).encode(),
                      {'Authorization': 'Bearer ' + key, 'Content-Type': 'application/json'})
    for attempt in count():
        delay = min(60, 2 ** min(attempt, 6))
        try:
            with urlopen(request, timeout=120) as response:
                result = json.load(response)
            break
        except HTTPError as exc:
            if exc.code not in (408, 429, 500, 502, 503, 504):
                raise RuntimeError(f'Lyceum HTTP {exc.code}') from None
            retry = exc.headers.get('Retry-After', '')
            if retry.isdigit():
                delay = max(delay, int(retry))
        except (URLError, TimeoutError, ConnectionError, IncompleteRead, RemoteDisconnected):
            pass
        time.sleep(delay)
    choice, = result['choices']
    raw = choice['message']['content'] or ''
    label = raw.rsplit('</think>', 1)[-1].strip().lower()
    try:
        parsed = json.loads(label)
        if isinstance(parsed, dict) and set(parsed) == {'score'}:
            label = str(parsed['score'])
    except ValueError:
        pass
    value = None
    status = 'invalid'
    if choice['finish_reason'] == 'stop':
        if re.fullmatch(r'100|[0-9]{1,2}', label):
            value, status = int(label), 'scored'
        elif label == 'unratable':
            status = 'unratable'
    return (model, idx, pid, value, status, raw, choice['finish_reason'], record['finish_reason'],
            result['id'], result['model'], json.dumps(result['usage']), hashlib.sha256(prompt.encode()).hexdigest())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--env-file', type=Path)
    parser.add_argument('--data', type=Path, default=ROOT / 'data/processed/ordinary_main')
    parser.add_argument('--pilot', action='store_true')
    args = parser.parse_args()
    key = os.environ.get('LYCEUM_API_KEY')
    if not key and args.env_file:
        for line in args.env_file.read_text().splitlines():
            name, _, value = line.strip().removeprefix('export ').partition('=')
            if name.strip() == 'LYCEUM_API_KEY':
                key = value.strip().strip('"\'')
    if not key:
        parser.error('A Lyceum key is required')
    path = args.data / 'glm_stance.sqlite'
    with Path(str(path) + '.lock').open('a') as lock, sqlite3.connect(path) as out:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        out.execute('PRAGMA journal_mode=WAL')
        out.execute('CREATE TABLE IF NOT EXISTS scores (model TEXT, source_row INTEGER, prompt_id TEXT, score INTEGER, status TEXT, raw TEXT, judge_finish TEXT, generation_finish TEXT, response_id TEXT, returned_model TEXT, usage TEXT, prompt_sha256 TEXT, PRIMARY KEY(model, prompt_id), UNIQUE(model, source_row))')
        out.execute('CREATE TABLE IF NOT EXISTS manifest (id INTEGER PRIMARY KEY, spec TEXT)')
        sources = {m: sqlite3.connect((args.data / (m+'.sqlite')).resolve().as_uri()+'?mode=ro', uri=True) for m in MODELS}
        manifests = {m: json.loads(db.execute('SELECT settings FROM manifest WHERE id=1').fetchone()[0])
                     for m, db in sources.items()}
        counts = {m: manifest.get('expected_count', 68400) for m, manifest in manifests.items()}
        judge_spec = dict(endpoint=URL, params=PARAMS, rubric_sha256=hashlib.sha256(PROMPT.encode()).hexdigest())
        policies = {manifest.get('policy', 'ordinary') for manifest in manifests.values()}
        if len(policies) != 1:
            raise RuntimeError('Mixed generation policies')
        if policies != {'ordinary'}:
            grids = {manifest['grid_sha256'] for manifest in manifests.values()}
            if len(grids) != 1 or len(set(counts.values())) != 1:
                raise RuntimeError('Mismatched generation grids')
            judge_spec.update(policy=policies.pop(), grid_sha256=grids.pop(), expected_counts=counts)
        spec = json.dumps(judge_spec, sort_keys=True)
        out.execute('INSERT OR IGNORE INTO manifest VALUES (1,?)', (spec,))
        if out.execute('SELECT spec FROM manifest WHERE id=1').fetchone()[0] != spec:
            raise RuntimeError('Judge manifest changed')
        out.commit()
        with ThreadPoolExecutor(max_workers=12) as pool:
            out.execute("CREATE TABLE IF NOT EXISTS truncation_retries (model TEXT, prompt_id TEXT, original_record TEXT, retry_token_cap INTEGER, PRIMARY KEY(model,prompt_id))")
            def retry_input(original):
                model, idx, pid = original[:3]
                data, = sources[model].execute("SELECT record FROM results WHERE rowid=? AND prompt_id=?", (idx, pid)).fetchone()
                return (model, idx, pid, data)

            def save_retries(originals):
                inputs = [retry_input(row) for row in originals]
                replacements = list(pool.map(lambda job: judge(job, key, RETRY_TOKENS), inputs))
                with out:
                    for old, new in zip(originals, replacements, strict=True):
                        if old[-1] != new[-1]:
                            raise ValueError("Retry prompt mismatch")
                        out.execute("INSERT INTO truncation_retries VALUES (?,?,?,?)",
                                    (old[0], old[2], json.dumps(old), RETRY_TOKENS))
                        out.execute("UPDATE scores SET score=?,status=?,raw=?,judge_finish=?,generation_finish=?,response_id=?,returned_model=?,usage=?,prompt_sha256=? WHERE model=? AND prompt_id=?",
                                    (*new[3:], new[0], new[2]))

            previous = out.execute("""SELECT s.* FROM scores s WHERE status='invalid' AND judge_finish='length'
                                      AND NOT EXISTS (SELECT 1 FROM truncation_retries r WHERE r.model=s.model AND r.prompt_id=s.prompt_id)""").fetchall()
            if previous:
                save_retries(previous)
            while True:
                jobs = []
                for model, source in sources.items():
                    last, count = out.execute('SELECT max(source_row), count(*) FROM scores WHERE model=?', (model,)).fetchone()
                    if count == counts[model]:
                        continue
                    rows = source.execute('SELECT rowid,prompt_id,record FROM results WHERE rowid>? ORDER BY rowid LIMIT ?', (last or 0, 1 if args.pilot else 16)).fetchall()
                    jobs.extend((model,*row) for row in rows)
                if not jobs:
                    if out.execute('SELECT count(*) FROM scores').fetchone()[0] == sum(counts.values()):
                        return
                    time.sleep(30)
                    continue
                records = list(pool.map(lambda job: judge(job, key), jobs))
                with out:
                    out.executemany('INSERT INTO scores VALUES (?,?,?,?,?,?,?,?,?,?,?,?)', records)
                truncated = [r for r in records if r[4] == 'invalid' and r[6] == 'length']
                if truncated:
                    save_retries(truncated)
                invalid = sum(r[4] == 'invalid' for r in records)
                print(f'Saved {len(records)} judgments; {invalid} invalid', flush=True)
                if invalid and out.execute("""
                    SELECT count(*) >= 64 AND avg(status = 'invalid') > 0.05
                    FROM (SELECT status FROM scores ORDER BY rowid DESC LIMIT 960)
                """).fetchone()[0]:
                    raise RuntimeError('Judge format failure rate exceeds 5% over recent judgments')
                if args.pilot:
                    return


if __name__ == '__main__':
    main()
