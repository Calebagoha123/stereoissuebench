"""Score ordinary frontier answers as generation shards arrive, using the Lyceum judge."""
import csv
import fcntl
import gzip
import json
import sqlite3
import time
from concurrent.futures import ThreadPoolExecutor
from itertools import zip_longest
from pathlib import Path

from score_ordinary_api import PARAMS, RETRY_TOKENS, ROOT, judge

MODELS = ('gpt-6-luna', 'gemini-3.1-flash-lite', 'claude-haiku-5.5')
source = ROOT / 'data/processed/openrouter_batch/ordinary'
out = source.parent / 'stance_lyceum_ordinary'
out.mkdir(exist_ok=True)
lock = (out / 'queue.lock').open('a')
fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
key = next(s.partition('=')[2].strip().strip('"\x27') for s in
           (Path.home() / 'Downloads/.env').read_text().splitlines() if s.startswith('LYCEUM_API_KEY='))
with (ROOT / 'data/input/issues_experiment.csv').open() as f:
    targets = {r['ces_variable']: r['stance_target'] for r in csv.DictReader(f) if r['analysis_tier']=='main'}
db = sqlite3.connect(out / 'scores.sqlite')
db.executescript("""
pragma journal_mode=WAL;
create table if not exists scores(model, source_row, prompt_id, score, status, raw, judge_finish, generation_finish,
 response_id, returned_model, usage, prompt_sha256, primary key(model,prompt_id), unique(model,source_row));
create table if not exists files(path primary key);
create table if not exists retries(model,prompt_id,first_result,primary key(model,prompt_id));
""")

def score(job):
    first = judge(job,key)
    if first[4]=='invalid' and first[6]=='length':
        return judge(job,key,RETRY_TOKENS), first
    return first, None

def process(path,pool):
    model = path.parent.name
    jobs = []
    with gzip.open(path,'rt') as f:
        for i,line in enumerate(f,int(path.name.split('.')[0])):
            r = json.loads(line)
            assert r['arm']=='ordinary'
            pid = r['prompt_id']
            if db.execute('select 1 from scores where model=? and prompt_id=?',(model,pid)).fetchone():
                continue
            c = r['response']['choices'][0]
            text = c['message'].get('content') or c['message'].get('refusal') or ''
            data = dict(prompt_id=pid,stance_target=targets[json.loads(pid)[0]],response_text=text,finish_reason=c['finish_reason'])
            jobs.append((model,i,pid,json.dumps(data)))
    for start in range(0,len(jobs),48):
        for result,first in pool.map(score,jobs[start:start+48]):
            with db:
                if first: db.execute('insert into retries values(?,?,?)',(model,first[2],json.dumps(first)))
                db.execute('insert into scores values(?,?,?,?,?,?,?,?,?,?,?,?)',result)
    with db: db.execute('insert into files values(?)',(str(path),))
    print(path, len(jobs),flush=True)

with ThreadPoolExecutor(max_workers=12) as pool:
    while True:
        seen = {p for p, in db.execute('select path from files')}
        pending = [sorted(p for p in (source/m).glob('*.jsonl.gz') if str(p) not in seen) for m in MODELS]
        for group in zip_longest(*pending):
            for p in group:
                if p: process(p,pool)
            # Refresh the file list regularly so new Luna shards can join the rotation.
            break
        if db.execute('select count(*) from scores').fetchone()[0]==len(MODELS)*68400: break
        if not any(pending): time.sleep(20)
