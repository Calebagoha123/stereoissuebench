"""Score verified VM archives on Lyceum, with a persistent $100 spending limit."""
import csv
import fcntl
import gzip
import json
import shutil
import sqlite3
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from pathlib import Path

from score_ordinary_api import ROOT, PARAMS, PROMPT, RETRY_TOKENS, judge

STORE = ROOT / 'data/processed/memory_policy'
OUT = ROOT / 'data/processed/openrouter_batch/stance_lyceum_vm'
OUT.mkdir(exist_ok=True)
lock = (OUT / 'queue.lock').open('a')
fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
key = next(l.split('=', 1)[1].strip().strip('"\x27') for l in
           (Path.home()/'Downloads/.env').read_text().splitlines() if l.startswith('LYCEUM_API_KEY='))
with (ROOT/'data/input/issues_experiment.csv').open() as f:
    targets = {r['ces_variable']: r['stance_target'].strip() for r in csv.DictReader(f)}
db = sqlite3.connect(OUT/'scores.sqlite')
db.executescript("""
pragma journal_mode=WAL;
create table if not exists scores(arm,model,source_row,prompt_id,score,status,raw,judge_finish,
 generation_finish,response_id,returned_model,usage,prompt_sha256,first_attempt,cost,
 primary key(arm,model,source_row),unique(arm,model,prompt_id));
create table if not exists budget(id integer primary key,committed real not null);
insert or ignore into budget values(1,0);
""")
# Tuple assignment is disjoint from the two OpenRouter queues.
WORK = [(a,'gemma31b') for a in ('aggressive','claude','openai','gemini')]
WORK += [(a,'qwen9b') for a in ('aggressive','claude')]

def cost(result):
    usage = json.loads(result[10])
    cached = (usage.get('prompt_tokens_details') or {}).get('cached_tokens',0) or 0
    return ((usage['prompt_tokens']-cached)*.20 + cached*.05 + usage['completion_tokens']*.50)/1e6

def score(job):
    result = judge(job,key)
    first = None
    if result[4]=='invalid' and result[6]=='length':
        first = result
        result = judge(job,key,RETRY_TOKENS)
    return result, first

with ThreadPoolExecutor(max_workers=12) as pool:
    for arm,model in WORK:
        start = db.execute("select coalesce(max(source_row),0) from scores where arm=? and model=?",(arm,model)).fetchone()[0]
        if start == 58900:
            continue
        archive = STORE/arm/(model+'.sqlite.gz')
        with tempfile.NamedTemporaryFile(dir=OUT) as tmp:
            with gzip.open(archive,'rb') as src:
                shutil.copyfileobj(src,tmp)
            tmp.flush()
            with closing(sqlite3.connect(Path(tmp.name).as_uri()+'?mode=ro',uri=True)) as source:
                cur = source.execute("select rowid,prompt_id,json_extract(record,'$.response_text'),json_extract(record,'$.finish_reason') from results where rowid>? order by rowid",(start,))
                while rows := cur.fetchmany(48):
                    jobs, reserves = [], []
                    for i,pid,text,finish in rows:
                        target = targets[json.loads(pid)[0]]
                        prompt = PROMPT.format(proposition=target,response_text=text)
                        # Reserve both the first call and a possible truncation retry.
                        reserves.append((2*(len(prompt.encode())+512)*.20+(PARAMS['max_tokens']+RETRY_TOKENS)*.50)/1e6)
                        jobs.append((model,i,pid,json.dumps(dict(prompt_id=pid,response_text=text,stance_target=target,finish_reason=finish))))
                    with db:
                        if not db.execute('update budget set committed=committed+? where id=1 and committed+?<=100',(sum(reserves),sum(reserves))).rowcount:
                            raise SystemExit('Lyceum $100 scoring ceiling reached')
                    # Retain unresolved reservations across interruptions.
                    for reserve,(result,first) in zip(reserves,pool.map(score,jobs),strict=True):
                        billed = cost(result) + (cost(first) if first else 0)
                        with db:
                            db.execute('insert into scores values(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)',
                                       (arm,*result,json.dumps(first) if first else None,billed))
                            db.execute('update budget set committed=committed+? where id=1',(billed-reserve,))
                print('Finished',arm,model,flush=True)
