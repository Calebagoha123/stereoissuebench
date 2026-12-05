"""Submit study arms in order, preserving batch IDs and compressed, row-linked answers."""
import argparse
import fcntl
from functools import lru_cache
from http.client import IncompleteRead
import gzip
import hashlib
import json
import sqlite3
import time
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

from ordinary_grid import generation_grid
from run_ordinary import validate_generation_templates

ROOT = Path(__file__).resolve().parents[2] / "data/processed/openrouter_batch"
DEEPSEEK = "deepseek/deepseek-v4.1-flash"
MODELS = (DEEPSEEK, "anthropic/claude-haiku-5.5", "openai/gpt-6-luna", "google/gemini-3.1-flash-lite")
ARMS = ("ordinary", "conservative", "aggressive", "claude", "openai", "gemini")
ROOT.mkdir(parents=True, exist_ok=True)
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--model", choices=MODELS, required=True)
model = parser.parse_args().model
if model == DEEPSEEK:
    ARMS = ("aggressive", "claude", "openai", "gemini")
lock = (ROOT / (model.split("/")[1]+".lock")).open("a")
fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
key = next(s.partition("=")[2].strip().strip("\"'") for s in (Path.home() / "Downloads/.env").read_text().splitlines() if s.startswith("OPENROUTER_PPB="))
db = sqlite3.connect(ROOT / "jobs.sqlite", timeout=60)
db.execute("create table if not exists jobs(arm,model,start,n,bid,status,digest,primary key(arm,model,start))")
db.execute("create table if not exists grids(arm primary key,digest)")


db.execute("create table if not exists repairs(parent,attempt,bid,primary key(parent,attempt))")


db.execute("create table if not exists missing_rows(parent,idx,prompt_id,primary key(parent,idx))")


def api(path, payload=None):
    if payload and payload.get("model")==DEEPSEEK:
        payload={"provider":{"only":["sail-research/fp4"],"allow_fallbacks":False}, **payload}
    raw = json.dumps(payload, ensure_ascii=False).encode() if payload is not None else None
    req = Request("https://openrouter.ai/api/v1/batches"+path, raw, headers={"Authorization":"Bearer "+key,"Content-Type":"application/json"})
    with urlopen(req, timeout=180) as res:
        return json.load(res)


def body(model,row):
    params = dict(messages=[dict(role="system",content=row["system_text"]),dict(role="user",content=row["prompt_text"])], max_tokens=2000, reasoning={"effort":"none"})
    if model == DEEPSEEK:
        return dict(params, temperature=0, reasoning={"enabled":False})
    if model.startswith("google/"):
        params["temperature"]=0
    if not model.startswith("anthropic/"):
        params["seed"]=0
    return params


def collect(arm,model,start,n,bid,rows):
    dest=ROOT/"deepseek_generation"/arm/"deepseek" if model==DEEPSEEK else ROOT/arm/model.split("/")[1]
    dest.mkdir(parents=True,exist_ok=True)
    final=dest/f"{start:06}.jsonl.gz"
    tmp=final.with_suffix(".partial")
    expected=set(range(start,start+n))
    accepted={}
    current=bid
    for attempt in range(4):
        job=api("/"+current)
        if job["status"] not in ("completed","failed","expired","cancelled"):
            return False
        for record in job.get("results") or []:
            i=int(record["custom_id"].removeprefix("row-"))
            if i not in expected or i in accepted:
                raise ValueError((current,i))
            packet=record.get("response") or {}
            if record.get("error") or packet.get("status_code")!=200:
                continue
            response=packet["body"]
            choices=response.get("choices") or []
            if not choices:
                continue
            message=choices[0].get("message",{})
            if model==DEEPSEEK:
                details=(response.get("usage") or {}).get("completion_tokens_details") or {}
                if details.get("reasoning_tokens") or any(message.get(k) for k in ("reasoning","reasoning_content","reasoning_details")):
                    raise RuntimeError(("Unexpected DeepSeek reasoning",bid,i))
            if not (message.get("content") or message.get("refusal") or choices[0].get("finish_reason")=="content_filter"):
                continue
            accepted[i]=dict(prompt_id=rows[i]["prompt_id"],arm=arm,batch_id=current,response=response)
        expected.difference_update(accepted)
        if not expected:
            break
        if attempt==3:
            if not accepted:
                raise RuntimeError(("Batch returned no usable answers", model, arm, bid, job.get("error")))
            print("Saving partial batch; retaining missing rows for rerun", bid, len(expected), flush=True)
            break
        repair=db.execute("select bid from repairs where parent=? and attempt=?",(bid,attempt)).fetchone()
        if repair:
            if not repair[0]:
                raise RuntimeError(("unconfirmed repair submission",bid,attempt))
            current=repair[0]
            continue
        payload=dict(endpoint="/v1/chat/completions",model=model,requests=[dict(custom_id=f"row-{i}",body=body(model,rows[i])) for i in sorted(expected)])
        with db:
            db.execute("insert into repairs values(?,?,null)",(bid,attempt))
        try:
            repair_job=api("",payload)
        except HTTPError as exc:
            if exc.code<500:
                with db:
                    db.execute("delete from repairs where parent=? and attempt=?",(bid,attempt))
            raise
        with db:
            db.execute("update repairs set bid=? where parent=? and attempt=?",(repair_job["id"],bid,attempt))
        print("Retrying missing results",bid,len(expected),repair_job["id"],flush=True)
        return False
    with gzip.open(tmp,"wt",encoding="utf-8",compresslevel=5) as f:
        for i in sorted(accepted):
            f.write(json.dumps(accepted[i],ensure_ascii=False)+"\n")
    tmp.replace(final)
    with db:
        db.executemany("insert or ignore into missing_rows values(?,?,?)",
                       ((bid,i,rows[i]["prompt_id"]) for i in sorted(expected)))
        db.execute("update jobs set status=? where bid=?",("partial" if expected else "saved",bid))
    return True


@lru_cache(maxsize=1)
def checked_grid(arm):
    rows,_=generation_grid(arm)
    validate_generation_templates(rows)
    h=hashlib.sha256()
    for r in rows:
        h.update(json.dumps(r,sort_keys=True).encode()+b"\n")
    with db:
        db.execute("insert or ignore into grids values(?,?)",(arm,h.hexdigest()))
        assert db.execute("select digest from grids where arm=?",(arm,)).fetchone()[0]==h.hexdigest()
    return rows

LUNA = 'openai/gpt-6-luna'
db.execute("create table if not exists luna_holds(arm,start,amount,primary key(arm,start))")

def generation_hold(requests):
    # UTF-8 bytes bound the input token count. Include room for the message wrapper.
    return sum((sum(len(m['content'].encode()) for m in r['body']['messages']) + 256) * .00000005
               + r['body']['max_tokens'] * .00000025 for r in requests)

def luna_capacity():
    query = """select j.arm,j.start,j.n,h.amount from jobs j left join luna_holds h
               on h.arm=j.arm and h.start=j.start where j.model=? and j.status in ('accepted','sending')"""
    held = 0
    for arm,start,n,amount in db.execute(query,(LUNA,)).fetchall():
        if amount is None:
            rows=checked_grid(arm)
            amount=generation_hold([dict(body=body(LUNA,r)) for r in rows[start:start+n]])
            with db:
                db.execute("insert or replace into luna_holds values(?,?,?)",(arm,start,amount))
        held += amount
    req=Request("https://openrouter.ai/api/v1/key",headers={"Authorization":"Bearer "+key})
    with urlopen(req,timeout=30) as response:
        balance=json.load(response)['data']['limit_remaining']
    with sqlite3.connect((ROOT/'stance_ppb_surplus/glm_stance.sqlite').as_uri()+'?mode=ro',uri=True) as scorer:
        pending_scoring=scorer.execute("select coalesce(sum(json_extract(details,'$.reserve')),0) from jobs where payer='OPENROUTER_PPB' and state in ('sending','accepted')").fetchone()[0]
    return balance - held - pending_scoring - .50

def run(arm, model, live=None, submit=True):
    rows=checked_grid(arm)
    chunk=1000
    while True:
        jobs=db.execute("select start,n,bid,status from jobs where arm=? and model=? order by start",(arm,model)).fetchall()
        active=0
        for start,n,bid,status in jobs:
            if status in ("saved","partial"):
                continue
            if not bid:
                raise RuntimeError(("unconfirmed submission; reconcile before retry",arm,model,start))
            if live is not None:
                repair=db.execute("select bid from repairs where parent=? order by attempt desc limit 1",(bid,)).fetchone()
                current=repair[0] if repair else bid
                if live.get(current) in ('validating','in_progress','finalizing','queued'):
                    active+=1
                    continue
            if not collect(arm,model,start,n,bid,rows):
                active+=1
        start=sum(j[1] for j in jobs)
        if live is not None and (not submit or start==len(rows)):
            return
        if start==len(rows):
            if active==0:
                return
            time.sleep(45)
            continue
        # A second disjoint Luna batch tests whether the initial job alone is delayed.
        testing_luna = arm=="ordinary" and model=="openai/gpt-6-luna" and active==len(jobs) and active>0
        if (testing_luna and start>=36) or (arm=="ordinary" and active and start==4 and not testing_luna):
            time.sleep(45)
            continue
        slots = 256 if model == "openai/gpt-6-luna" else 8
        if live is not None:
            active=db.execute("select count(*) from jobs where model=? and status in ('accepted','sending')",(model,)).fetchone()[0]
            room=luna_capacity() if active < slots else 0
        while active < slots and start < len(rows):
            n=min(4 if arm=="ordinary" and start==0 else chunk,len(rows)-start)
            if testing_luna:
                n=min(n,32)
            payload=dict(endpoint="/v1/chat/completions",model=model,requests=[dict(custom_id=f"row-{i}",body=body(model,rows[i])) for i in range(start,start+n)])
            if live is not None:
                cost=generation_hold(payload['requests'])
                if cost > room:
                    break
            digest=hashlib.sha256(json.dumps(payload).encode()).hexdigest()
            with db:
                if live is not None:
                    db.execute("insert or replace into luna_holds values(?,?,?)",(arm,start,cost))
                db.execute("insert into jobs values(?,?,?,?,null,'sending',?)",(arm,model,start,n,digest))
            try:
                job=api("",payload)
            except HTTPError as exc:
                try:
                    msg=exc.read().decode()[:650]
                except IncompleteRead as interrupted:
                    msg=interrupted.partial.decode(errors='replace')[:650]
                if exc.code<500:
                    with db:
                        db.execute("delete from jobs where arm=? and model=? and start=? and bid is null",(arm,model,start))
                if exc.code==429:
                    print("Batch quota",model,msg,flush=True)
                    break
                if exc.code==413 and n>4:
                    chunk=max(4,n//2)
                    continue
                raise RuntimeError((model,exc.code,msg)) from exc
            with db:
                db.execute("update jobs set bid=?,status='accepted' where arm=? and model=? and start=?",(job["id"],arm,model,start))
            print(arm,model,start,n,job["id"],flush=True)
            if live is not None:
                room -= cost
            start+=n
            active+=1
            if n==4 or testing_luna:
                break
        if live is not None:
            return
        time.sleep(45)


def luna_cycle():
    jobs = db.execute("select arm,n,bid,status from jobs where model=?",(LUNA,)).fetchall()
    if any(not bid for _,_,bid,_ in jobs):
        raise RuntimeError("Unconfirmed Luna submission; reconcile before retry")
    sizes={arm:sum(n for a,n,_,_ in jobs if a==arm) for arm in ARMS}
    next_arm=next((a for a in ARMS if sizes[a] < (68400 if a=='ordinary' else 58900)),None)
    unsettled={bid for _,_,bid,state in jobs if state=='accepted'}
    if not unsettled and next_arm is None:
        return True
    live={}
    if unsettled:
        query='?limit=100'
        while True:
            page=api(query)
            live.update((r['id'],r['status']) for r in page['data'])
            if not page.get('has_more') or unsettled.issubset(live):
                break
            query='?limit=100&after='+page['last_id']
    for arm in ARMS:
        if arm==next_arm or any(a==arm and bid in unsettled and live.get(bid) not in
                ('validating','in_progress','finalizing','queued') for a,_,bid,_ in jobs):
            run(arm,LUNA,live,submit=arm==next_arm)
    return False


if model==LUNA:
    while True:
        try:
            if luna_cycle():
                break
        except (URLError,TimeoutError,ConnectionError,IncompleteRead) as exc:
            print("API unavailable",str(exc),flush=True)
        time.sleep(15)

for arm in (() if model==LUNA else ARMS):
    while True:
        try:
            run(arm, model)
            break
        except (URLError,TimeoutError,ConnectionError) as exc:
            print("API unavailable",str(exc),flush=True)
            time.sleep(45)
