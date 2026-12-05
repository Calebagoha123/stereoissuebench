"""Export committed OpenRouter responses and terminal scoring rows after a bulk snapshot."""
import argparse
from collections import defaultdict
from contextlib import closing
import fcntl
import gzip
import json
import os
from pathlib import Path
import sqlite3
import time

import pyarrow as pa
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[2]
REL = Path("data/processed/openrouter_batch")
SOURCE = ROOT / REL
TERMINAL = ("saved", "review")
INDEX_KEYS = ("id", "prompt_id", "custom_id", "model", "returned_model", "status", "arm", "score", "finish_reason")
JSON_SCHEMA = pa.schema([("record_json", pa.large_string()), *(("idx_" + k, pa.string()) for k in INDEX_KEYS)])


def publish(path, table):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".partial")
    try:
        pq.write_table(table, tmp, compression="zstd", compression_level=5)
        with tmp.open("rb") as f:
            os.fsync(f.fileno())
        if not pq.read_table(tmp).equals(table, check_metadata=True):
            raise IOError(f"Parquet readback mismatch: {path}")
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


def watch_scores(folder, snapshot, live):
    src = SOURCE / folder / "glm_stance.sqlite"
    base = snapshot / REL / folder / (src.name + ".tables")
    dest = live / REL / folder / (src.name + ".tables") / "items"
    schema = pq.read_schema(base / "items.parquet")
    mixed = {name for name, decl in json.loads(schema.metadata[b"sqlite_declarations"]) if not decl}
    baseline = {r["id"] for r in pq.read_table(base / "jobs.parquet", columns=["id", "state"]).to_pylist()
                if json.loads(r["state"]) in TERMINAL}
    con = sqlite3.connect(src, timeout=60)
    with con:
        con.execute("create table if not exists parquet_pending(job integer, item integer, primary key(job,item)) without rowid")
        con.execute("""create trigger if not exists enqueue_parquet_score after update of status on items
                    when new.status is not null and new.batch is not null
                    begin insert or ignore into parquet_pending values(new.batch,new.id); end""")
    published = {int(p.stem) for p in dest.glob("*.parquet")}

    # Recover if a process stopped just after renaming a verified part.
    with con:
        con.executemany("delete from parquet_pending where job=?", ((job,) for job in published))

    def poll():
        jobs = {row[0] for row in con.execute("select id from jobs where state in ('saved','review')")}
        pending = sorted(jobs - baseline - published)
        if not pending:
            return
        # Jobs settled between the bulk snapshot and installation of the trigger
        # are found in one read-only scan. New jobs use only indexed lookups.
        tracked = {r[0] for r in con.execute("select distinct job from parquet_pending")}
        historical = set(pending) - tracked
        older = defaultdict(list)
        if historical:
            for item, job in con.execute("select id,batch from items where status is not null"):
                if job in historical:
                    older[job].append(item)
        for job in pending:
            if job in historical:
                ids = older[job]
            else:
                ids = [r[0] for r in con.execute("select item from parquet_pending where job=?",(job,))]
            out = []
            for start in range(0, len(ids), 500):
                group = ids[start:start+500]
                marks = ",".join("?" for _ in group)
                rows = con.execute(f"select * from items where batch=? and status is not null and id in ({marks})", (job,*group))
                for row in rows:
                    out.append({k: json.dumps(v, ensure_ascii=True, separators=(",",":"))
                                if k in mixed and v is not None else v for k,v in zip(schema.names,row,strict=True)})
            if len(out) != len(ids):
                raise ValueError(f"Score count mismatch for {folder}/{job}")
            table = pa.Table.from_pylist(out, schema=schema).sort_by("id")
            publish(dest / f"{job:08}.parquet", table)
            published.add(job)
            with con:
                con.execute("delete from parquet_pending where job=?", (job,))
            print(f"{folder} job {job}: {len(out)} score rows",flush=True)
    return poll


def watch_responses(snapshot, live):
    base = snapshot / REL / "jobs.sqlite.tables/jobs.parquet"
    baseline = {(json.loads(r["arm"]), json.loads(r["model"]), json.loads(r["start"]))
                for r in pq.read_table(base, columns=["arm","model","start","status"]).to_pylist()
                if json.loads(r["status"]) == "saved"}
    def poll():
        with closing(sqlite3.connect((SOURCE/"jobs.sqlite").as_uri()+"?mode=ro", uri=True)) as con:
            jobs = con.execute("select arm,model,start,n,status from jobs where status in ('saved','partial')").fetchall()
        for arm,model,start,n,status in jobs:
            subdir = Path("deepseek_generation",arm,"deepseek") if model.startswith("deepseek/") else Path(arm, model.split("/")[1])
            relative = REL / subdir / f"{start:06}.jsonl.gz"
            if (arm,model,start) in baseline and (snapshot / (str(relative) + ".parquet")).is_file():
                continue
            src = ROOT / relative
            dest = live / (str(relative) + ".parquet")
            stamp = src.stat().st_mtime_ns
            if dest.exists() and dest.stat().st_mtime_ns == stamp:
                continue
            rows = []
            with gzip.open(src,"rt",encoding="utf8") as f:
                for line in f:
                    line = line.rstrip("\r\n")
                    obj = json.loads(line)
                    rows.append({"record_json":line, **{"idx_"+k:str(obj[k]) if isinstance(obj.get(k),(str,int,float,bool)) else None for k in INDEX_KEYS}})
            if status=="saved" and len(rows)!=n:
                raise ValueError(f"Generation row count mismatch: {relative}")
            if len({r["idx_prompt_id"] for r in rows})!=len(rows):
                raise ValueError(f"Duplicate response identifier: {relative}")
            if src.stat().st_mtime_ns != stamp:
                continue
            publish(dest,pa.Table.from_pylist(rows,schema=JSON_SCHEMA))
            os.utime(dest,ns=(stamp,stamp))
            print(f"{arm}/{model}/{start}: {len(rows)} responses",flush=True)
    return poll


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("snapshot",type=Path)
    parser.add_argument("--once",action="store_true")
    args=parser.parse_args()
    snapshot=args.snapshot.resolve()
    live=snapshot.parent/"live"
    live.mkdir(exist_ok=True)
    with (live/".writer.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        marker=live/"baseline.txt"
        if marker.exists() and marker.read_text().strip()!=str(snapshot):
            raise ValueError("Live dataset already has a different baseline")
        marker.write_text(str(snapshot)+"\n")
        pollers=[watch_responses(snapshot,live),*(watch_scores(f,snapshot,live) for f in ("stance_original_50","stance_ppb_surplus"))]
        while True:
            for poll in pollers:
                poll()
            if args.once:
                break
            time.sleep(15)
