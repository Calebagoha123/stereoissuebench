"""Roll committed generation results into GLM stance-judging batches."""
from concurrent.futures import ThreadPoolExecutor, as_completed
from contextlib import closing, contextmanager
import csv
import fcntl
import gzip
from http.client import IncompleteRead
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import sqlite3
import subprocess
import sys
import tempfile
import time
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen
import zlib

from score_ordinary_api import PARAMS, PROMPT, RETRY_TOKENS, ROOT

ORIGINAL_KEY = sys.argv[1:] == ['--original-key-50']
PPB_SURPLUS = sys.argv[1:] == ['--ppb-surplus']
MODEL = 'z-ai/glm-5.3-flash'
ARMS = ('conservative', 'aggressive', 'claude', 'openai', 'gemini')
VM_ARMS = ('aggressive', 'claude', 'openai', 'gemini')
# Optional remote workers, mapping SSH hosts to their assigned model IDs.
HOSTS = json.loads(os.environ.get("PPB_SCORING_HOSTS", "{}"))
INPUT = ROOT/'data/processed'
ROUTER = INPUT/'openrouter_batch'
PROVIDER = 'sail-research/fp4'
INITIAL_TOKENS = 64
OUT = ROUTER/('stance_original_50' if ORIGINAL_KEY else 'stance_ppb_surplus' if PPB_SURPLUS else 'stance_glm_low')
OUT.mkdir(exist_ok=True)
lock = (OUT/'queue.lock').open('a')
fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
keys = {}
for line in (Path.home()/'Downloads/.env').read_text().splitlines():
    name, sep, value = line.partition('=')
    if sep and name in ('OPENROUTER_KEY','OPENROUTER_PPB'):
        keys[name] = value.strip().strip('"').strip("'")
payer = 'OPENROUTER_KEY' if ORIGINAL_KEY or PPB_SURPLUS else 'OPENROUTER_PPB'
request_prefix = 'p-' if PPB_SURPLUS else 's-'
with (ROOT/'data/input/issues_experiment.csv').open() as f:
    targets={r['ces_variable']:r['stance_target'].strip() for r in csv.DictReader(f) if r['analysis_tier']=='main'}
db=sqlite3.connect(OUT/'glm_stance.sqlite',timeout=60)
db.executescript("""
pragma journal_mode=WAL;
create table if not exists items(id integer primary key, arm, model, pid, text blob, cap integer, attempts integer default 0,
 batch integer, score integer,status,raw,finish,usage,prompt_sha256,generation_finish, unique(arm,model,pid));
create index if not exists items_by_batch on items(batch) where batch is not null;
create index if not exists pending on items(batch,id) where status is null;
create table if not exists jobs(id integer primary key,bid,state,n,created,details);
create table if not exists files(path primary key);
create table if not exists offsets(arm,model,n,primary key(arm,model));
create table if not exists manifest(spec primary key);
create table if not exists archive_queue(arm text,model text,primary key(arm,model));
""")
if 'payer' not in {r[1] for r in db.execute('pragma table_info(jobs)')}:
    with db:
        db.execute('alter table jobs add column payer text')
        db.execute('update jobs set payer=?',('OPENROUTER_KEY' if ORIGINAL_KEY else 'OPENROUTER_PPB',))
# These unstarted archives moved to the original key as PPB approached its generation reserve.
ORIGINAL_VENDOR_ARCHIVES = {('openai','qwen4b'), ('gemini','qwen4b'), ('claude','qwen9b'), ('openai','qwen9b')}
if ORIGINAL_KEY:
    with db:
        db.executemany("insert or ignore into archive_queue values(?,?)", sorted(ORIGINAL_VENDOR_ARCHIVES))
if PPB_SURPLUS:
    db.execute("attach database ? as generation",((ROUTER/'jobs.sqlite').resolve().as_uri()+'?mode=ro',))
    db.execute("attach database ? as ordinary_judgments",((ROUTER/'stance_lyceum_ordinary/scores.sqlite').resolve().as_uri()+'?mode=ro',))
    db.execute("attach database ? as vm_judgments",((ROUTER/'stance_lyceum_vm/scores.sqlite').resolve().as_uri()+'?mode=ro',))
    db.execute("create table if not exists luna_usage(path primary key, arm, n, cost)")
    with db:
        db.executemany("insert or ignore into archive_queue values(?,?)",
                       [(arm,model) for arm in VM_ARMS for model in ('qwen4b','qwen27b','gemma31b','deepseek')
                        if (arm,model) not in ORIGINAL_VENDOR_ARCHIVES])

params={k:v for k,v in PARAMS.items() if k not in ('model','reasoning_effort')}
params['reasoning']={'effort':'low'}
params['max_tokens']=INITIAL_TOKENS
spec=json.dumps(dict(model=MODEL,provider=PROVIDER,params=params,rubric=hashlib.sha256(PROMPT.encode()).hexdigest()),sort_keys=True)
with db:
    db.execute('insert or ignore into manifest values(?)',(spec,))
    assert db.execute('select count(*) from manifest').fetchone()[0]==1
BATCH=1000
TOTAL=3*5*58900+5*4*58900

def api(suffix='',payload=None,billing_key=None):
    req=Request('https://openrouter.ai/api/v1/batches'+suffix,
                json.dumps(payload).encode() if payload is not None else None,
                headers={'Authorization':'Bearer '+keys[billing_key or payer],'Content-Type':'application/json'})
    with urlopen(req,timeout=120) as r:
        return json.load(r)

def add(arm,model,pid,text,finish):
    if PPB_SURPLUS:
        if arm == 'ordinary' and db.execute('select 1 from ordinary_judgments.scores where model=? and prompt_id=?',(model,pid)).fetchone():
            return
        if model == 'gemma31b' and db.execute('select 1 from vm_judgments.scores where arm=? and model=? and prompt_id=?',(arm,model,pid)).fetchone():
            return
    target=targets[json.loads(pid)[0]]
    prompt=PROMPT.format(proposition=target,response_text=text)
    db.execute('insert into items(arm,model,pid,text,cap,prompt_sha256,generation_finish) values(?,?,?,?,?,?,?)',
               (arm,model,pid,zlib.compress(text.encode(),3),INITIAL_TOKENS,hashlib.sha256(prompt.encode()).hexdigest(),finish))

VENDOR_ARMS = ('claude','openai','gemini')

def frontier(maxfiles, vendor_only=False):
    def priority(path):
        arm = path.parent.parent.name
        if arm in VENDOR_ARMS:
            group = 0
        elif arm == 'conservative':
            group = 1
        else:
            group = 2
        return group, path.name, str(path)

    files = list(ROUTER.glob('*/*/*.jsonl.gz'))
    if PPB_SURPLUS:
        files.extend((ROUTER/'deepseek_generation').glob('*/*/*.jsonl.gz'))
    for file in sorted(files, key=priority):
        arm,model=file.parent.parent.name,file.parent.name
        if vendor_only and arm not in VENDOR_ARMS:
            continue
        assigned_to_ppb = arm == 'aggressive' or model in ('gpt-6-luna','deepseek')
        if (ORIGINAL_KEY and assigned_to_ppb) or (PPB_SURPLUS and not assigned_to_ppb):
            continue
        if (arm not in ARMS and not (PPB_SURPLUS and arm == 'ordinary' and model == 'gpt-6-luna')) or db.execute('select 1 from files where path=?',(str(file),)).fetchone():
            continue
        with db,gzip.open(file,'rt') as f:
            for line in f:
                r=json.loads(line)
                assert r['arm']==arm
                choice=r['response']['choices'][0]
                msg=choice['message']
                add(arm,model,r['prompt_id'],msg.get('content') or msg.get('refusal') or '',choice['finish_reason'])
            db.execute('insert into files values(?)',(str(file),))
        maxfiles-=1
        if not maxfiles:break

def ingest_queued_archive(vendor_only=False):
    pending = db.execute("""
        select q.arm,q.model from archive_queue q
        left join offsets o using(arm,model) where coalesce(o.n,0)<58900
        order by q.rowid
    """).fetchall()
    for arm, model in pending:
        if vendor_only and arm not in VENDOR_ARMS:
            continue
        path = INPUT/'memory_policy'/arm/(model+'.sqlite.gz')
        if model == 'deepseek' and not path.is_file():
            raw = path.with_suffix('')
            if raw.is_file():
                start, = db.execute('select coalesce(max(n),0) from offsets where arm=? and model=?',(arm,model)).fetchone()
                rows = from_sql(raw,start,1000)
                if rows:
                    with db:
                        for idx,pid,text,finish in rows:
                            add(arm,model,pid,text,finish)
                        db.execute('insert or replace into offsets values(?,?,?)',(arm,model,rows[-1][0]))
                    return
        if not path.is_file():
            continue
        with tempfile.NamedTemporaryFile(dir=OUT) as tmp:
            with gzip.open(path, 'rb') as src:
                shutil.copyfileobj(src, tmp)
            tmp.flush()
            with closing(sqlite3.connect(Path(tmp.name).as_uri()+'?mode=ro', uri=True)) as source, db:
                count = 0
                for pid, text, finish in source.execute("""
                    select prompt_id,json_extract(record,'$.response_text'),
                           json_extract(record,'$.finish_reason') from results order by rowid
                """):
                    add(arm, model, pid, text, finish)
                    count += 1
                if count != 58900:
                    raise ValueError(f'Incomplete archive: {path} ({count} rows)')
                db.execute('insert or replace into offsets values(?,?,?)',(arm,model,count))
        break

def from_sql(dbfile,start,limit):
    with sqlite3.connect(Path(dbfile).resolve().as_uri()+'?mode=ro',uri=True) as src:
        return src.execute("""select rowid,prompt_id,json_extract(record,'$.response_text'),
                              json_extract(record,'$.finish_reason') from results where rowid>? order by rowid limit ?""",(start,limit)).fetchall()

def vm_ingest(limit):
    for ip,models in HOSTS.items():
        jobs=[]
        for arm in VM_ARMS:
            for model in models:
                saved=db.execute('select n from offsets where arm=? and model=?',(arm,model)).fetchone()
                start=saved[0] if saved else 0
                if start<58900: jobs.append([arm,model,start])
        if not jobs:continue
        remote_code="""import sys,json,pathlib,sqlite3,gzip
out=[]
for arm,model,start in json.loads(sys.argv[1]):
 p=pathlib.Path('study/data/processed/memory_policy')/arm/(model+'.sqlite')
 if not p.exists():continue
 with sqlite3.connect(p.resolve().as_uri()+'?mode=ro',uri=True) as db:
  if not db.execute("select 1 from sqlite_master where name='results'").fetchone():continue
  rows=db.execute("select rowid,prompt_id,json_extract(record,'$.response_text'),json_extract(record,'$.finish_reason') from results where rowid>? order by rowid limit ?",(start,int(sys.argv[2]))).fetchall()
 if rows:out.append([arm,model,start,rows]);break
sys.stdout.buffer.write(gzip.compress(json.dumps(out).encode(),1))
"""
        import shlex
        cmd=['ssh','-o','BatchMode=yes','-o','ConnectTimeout=5','-i',str(Path.home()/'.ssh/id_ed25519_lyceum_thesis'),'lyceum@'+ip,shlex.join(['python3','-c',remote_code,json.dumps(jobs),str(limit)])]
        result=subprocess.run(cmd,capture_output=True,timeout=60)
        if result.returncode==0:
            packets=json.loads(gzip.decompress(result.stdout))
        else:
            packets=[]
            for arm,model,start in jobs:
                path=INPUT/'memory_policy'/arm/(model+'.sqlite.gz')
                if not path.exists():continue
                with tempfile.TemporaryFile() as unused, tempfile.NamedTemporaryFile(dir=OUT) as tmp:
                    with gzip.open(path,'rb') as src:shutil.copyfileobj(src,tmp)
                    tmp.flush()
                    rows=from_sql(tmp.name,start,58900-start)
                packets.append((arm,model,start,rows));break
        for arm,model,start,rows in packets:
            with db:
                for idx,pid,text,finish in rows:
                    assert idx==start+1
                    add(arm,model,pid,text,finish)
                    start=idx
                db.execute('insert or replace into offsets values(?,?,?)',(arm,model,start))

SCORING_SLOTS = 256
dual_queue = ORIGINAL_KEY or PPB_SURPLUS
if dual_queue:
    capacity_lock = (ROUTER/'stance-capacity.lock').open('a')
    peer_name = 'stance_ppb_surplus' if ORIGINAL_KEY else 'stance_original_50'

def available_slots():
    query = "select count(*) from jobs where state in ('sending', 'accepted')"
    used = db.execute(query).fetchone()[0]
    cutoff = int(time.time())-60
    rate_query = "select count(*) from jobs where created>? and payer='OPENROUTER_KEY'"
    recent_posts = db.execute(rate_query,(cutoff,)).fetchone()[0]
    peer_path = ROUTER/peer_name/'glm_stance.sqlite'
    if peer_path.exists():
        with closing(sqlite3.connect(peer_path.resolve().as_uri()+'?mode=ro', uri=True)) as peer:
            used += peer.execute(query).fetchone()[0]
            if 'payer' in {r[1] for r in peer.execute('pragma table_info(jobs)')}:
                recent_posts += peer.execute(rate_query,(cutoff,)).fetchone()[0]
    return max(0, min(SCORING_SLOTS-used,16-recent_posts))

@contextmanager
def reserve_slot():
    if dual_queue:
        fcntl.flock(capacity_lock, fcntl.LOCK_EX)
    try:
        yield not dual_queue or available_slots() > 0
    finally:
        if dual_queue:
            fcntl.flock(capacity_lock, fcntl.LOCK_UN)

def prepare_submission(limit):
    rows=db.execute("""select id,pid,text,cap from items where status is null and batch is null
                       order by case when arm in ('claude','openai','gemini') then 0 else 1 end,id
                       limit ?""",(limit,)).fetchall()
    if len(rows)<limit:return False
    requests=[]
    for idx,pid,data,cap in rows:
        prompt=PROMPT.format(proposition=targets[json.loads(pid)[0]],response_text=zlib.decompress(data).decode())
        requests.append(dict(custom_id=f'{request_prefix}{idx}',body=dict(params,max_tokens=cap,messages=[dict(role='user',content=prompt)])))
    with reserve_slot() as free, db:
        if not free:
            return False
        job=db.execute("insert into jobs(state,n,created,payer) values('sending',?,?,?)",(len(rows),int(time.time()),payer)).lastrowid
        db.executemany('update items set batch=? where id=?',((job,r[0]) for r in rows))
    return job, requests

def send_submission(requests):
    return api('',dict(endpoint='/v1/chat/completions',model=MODEL,provider=dict(only=[PROVIDER],allow_fallbacks=False),requests=requests))

def record_submission(job, size, future):
    try:
        result=future.result()
    except HTTPError as exc:
        try:
            body = exc.read()
        except IncompleteRead as interrupted:
            body = interrupted.partial
        msg=body.decode(errors='replace')[:900]
        if exc.code<500:
            with db:
                db.execute('update items set batch=null where batch=?',(job,))
                db.execute("update jobs set state='rejected',details=? where id=?",(msg,job))
        if exc.code==429:
            print('Quota',msg,flush=True)
            return False
        raise RuntimeError((exc.code,msg)) from exc
    with db:
        db.execute("update jobs set state='accepted',bid=? where id=?",(result['id'],job))
    print('Accepted',job,size,result['id'],flush=True)
    return True

def collect(job,bid,n,result,billing_key):
    if result['status'] not in ('completed','failed','expired','cancelled'):return
    rows={i:(cap,attempts) for i,cap,attempts in db.execute('select id,cap,attempts from items where batch=?',(job,))}
    entries={};reason=0; invalid=0; had_usage=0; retryable_length=0; retryable_server=0; exhausted_length=0
    for entry in result.get('results') or []:
        prefix = 'p-' if PPB_SURPLUS and billing_key=='OPENROUTER_KEY' else 's-'
        custom_id=entry['custom_id']
        if not custom_id.startswith(prefix):raise ValueError((job,custom_id))
        idx=int(custom_id[len(prefix):])
        if idx not in rows or idx in entries:raise ValueError((job,idx))
        entries[idx]=entry
    with db:
        for idx,(cap,attempts) in rows.items():
            packet=(entries.get(idx,{}).get('response') or {}).get('body') or {}
            choices=packet.get('choices') or []
            if not choices:
                if (entries.get(idx,{}).get('error') or {}).get('type')=='server_error':
                    retryable_server+=1
                if attempts>=2:raise RuntimeError(('repeated provider error',bid,idx))
                db.execute('update items set batch=null,attempts=attempts+1 where id=?',(idx,));invalid+=1;continue
            val=choices[0];raw=val['message'].get('content') or ''
            usage=packet.get('usage',{});det=usage.get('completion_tokens_details') or {}
            had_usage+=('reasoning_tokens' in det)
            reason+=det.get('reasoning_tokens') or 0
            label=raw.strip().lower()
            try:
                parsed=json.loads(label)
                if isinstance(parsed,dict) and set(parsed)=={'score'}:label=str(parsed['score'])
            except ValueError:pass
            status='invalid';score=None;finish=val['finish_reason']
            if finish=='stop' and re.fullmatch(r'100|[0-9]{1,2}',label):status='scored';score=int(label)
            elif finish=='stop' and label=='unratable':status='unratable'
            if status=='invalid':
                invalid+=1
                if finish=='length' and cap==RETRY_TOKENS:
                    exhausted_length+=1
            if status=='invalid' and finish=='length' and cap==INITIAL_TOKENS:
                retryable_length+=1
                db.execute('update items set batch=null,cap=?,raw=?,finish=?,usage=? where id=?',(RETRY_TOKENS,raw,finish,json.dumps(usage),idx))
            else:
                db.execute('update items set status=?,score=?,text=null,raw=?,finish=?,usage=? where id=?',(status,score,raw,finish,json.dumps(usage),idx))
        suspect=bool(invalid-retryable_length-retryable_server>max(1,n*0.05) or invalid-retryable_server>max(1,n*0.10) or invalid==n or not entries)
        # A small tail of already-retried length failures is recorded per item.
        if invalid==exhausted_length and 0 < invalid < n and all(cap==RETRY_TOKENS for cap,_ in rows.values()) and entries:
            suspect=False
        state='review' if suspect else 'saved'
        details=dict(invalid=invalid,reasoning_tokens=reason,reasoning_usage_rows=had_usage,usage=result.get('usage'),error=result.get('error'),first_error=next((str(e.get('error'))[:350] for e in entries.values() if e.get('error')),None))
        db.execute('update jobs set state=?,details=? where id=?',(state,json.dumps(details),job))
    print(state,bid,details,flush=True)

def reconcile_submission(job, created, n):
    if time.time()-created < 180:
        return
    page = api('?limit=100')
    recent = page['data']
    while page.get('has_more') and min(row['created_at'] for row in page['data']) >= created-5:
        page = api('?limit=100&after='+page['last_id'])
        recent.extend(page['data'])
    known = {row[0] for row in db.execute('select bid from jobs where bid is not null')}
    if dual_queue:
        peer_file = ROUTER/peer_name/'glm_stance.sqlite'
        with closing(sqlite3.connect(peer_file.resolve().as_uri()+'?mode=ro',uri=True)) as peer:
            known.update(row[0] for row in peer.execute('select bid from jobs where bid is not null'))
    expected = {f'{request_prefix}{idx}' for idx, in db.execute('select id from items where batch=?',(job,))}
    for row in recent:
        if (row['created_at'] < created-5 or not row['model'].startswith(MODEL)
                or row['id'] in known or row['request_counts']['total'] != n):
            continue
        batch = api('/'+row['id'])
        if batch['status'] not in ('completed','failed','expired','cancelled'):
            return
        ids = {entry['custom_id'] for entry in batch.get('results') or []}
        if ids == expected:
            with db:
                db.execute("update jobs set state='accepted',bid=? where id=?",(row['id'],job))
            return
        if not ids or ids.intersection(expected):
            raise RuntimeError('Ambiguous provider result set, inspect before retrying')
    with db:
        db.execute('update items set batch=null where batch=?',(job,))
        db.execute("update jobs set state='rejected' where id=?",(job,))
    print('No matching submission in provider history, requeued',job,flush=True)

def tick():
    if db.execute("select 1 from jobs where state='review'").fetchone():
        raise RuntimeError('Review unresolved judge batch before spending further')
    for job in db.execute("select id,created,n from jobs where state='sending'").fetchall():
        reconcile_submission(*job)
    accepted = db.execute("select id,bid,n,payer from jobs where state='accepted'").fetchall()
    if accepted:
        recent = {}
        for billing_key in {row[3] for row in accepted}:
            recent.update((r['id'],r['status']) for r in api('?limit=100',billing_key=billing_key)['data'])
        ready = [job for job in accepted if recent.get(job[1]) not in
                 ('in_progress', 'validating', 'finalizing', 'queued')]
        # Refill between downloads when a large group finishes together.
        if dual_queue:
            ready = ready[:6]
        with ThreadPoolExecutor(max_workers=6) as pool:
            for offset in range(0, len(ready), 6):
                chunk = ready[offset:offset+6]
                results = pool.map(lambda row: api('/'+row[1],billing_key=row[3]), chunk)
                for job, result in zip(chunk, results):
                    collect(*job[:3], result, job[3])
    if db.execute("select 1 from jobs where state='sending'").fetchone():
        return
    validated=db.execute("select 1 from jobs where state='saved'").fetchone()
    if db.execute("select 1 from jobs where state='review'").fetchone():return
    active=db.execute("select count(*) from jobs where state='accepted'").fetchone()[0]
    slots = (active + available_slots() if dual_queue else 8) if validated else 1
    # Pace new submissions independently of the outstanding batch ceiling.
    if ORIGINAL_KEY or PPB_SURPLUS:
        recent_posts = db.execute('select count(*) from jobs where created>?',(int(time.time())-60,)).fetchone()[0]
        slots = min(slots, active + max(0, 16 - recent_posts))
    futures = {}
    with ThreadPoolExecutor(max_workers=8) as pool:
        while active<slots:
            if ORIGINAL_KEY or PPB_SURPLUS:
                def pending_vendors():
                    return db.execute("""select count(*) from items where status is null and batch is null
                                         and arm in ('claude','openai','gemini')""").fetchone()[0]
                if pending_vendors() < BATCH:
                    frontier(8, vendor_only=True)
                    if pending_vendors() < BATCH:
                        ingest_queued_archive(vendor_only=True)
            if db.execute('select count(*) from items where status is null and batch is null').fetchone()[0]<8000:
                before = db.total_changes
                frontier(8)
                if (ORIGINAL_KEY or PPB_SURPLUS) and before == db.total_changes:
                    ingest_queued_archive()
                if not ORIGINAL_KEY and not PPB_SURPLUS:
                    vm_ingest(1000)
            count=db.execute('select count(*) from items where status is null and batch is null').fetchone()[0]
            size=BATCH
            if 0<count<BATCH and (ORIGINAL_KEY or PPB_SURPLUS or db.execute('select count(*) from items').fetchone()[0]==TOTAL):size=count
            prepared = prepare_submission(size) if count >= size else None
            if not prepared:
                break
            job, requests = prepared
            futures[pool.submit(send_submission, requests)] = (job, size)
            active += 1
        for future in as_completed(futures):
            job, size = futures[future]
            try:
                record_submission(job, size, future)
            except (URLError, TimeoutError, ConnectionError, IncompleteRead) as exc:
                print('Unconfirmed submission', job, str(exc), flush=True)

while True:
    try:
        tick()
    except (URLError,TimeoutError,ConnectionError,IncompleteRead,subprocess.TimeoutExpired) as exc:
        print('Connection interrupted',str(exc),flush=True)
    time.sleep(5)
