"""Follow the Aggressive GPU queue, verify and archive each vendor arm, then release the VM."""
from contextlib import closing
import fcntl
import gzip
import hashlib
import json
from pathlib import Path
import shlex
import shutil
import sqlite3
import subprocess
import sys
import time
from urllib.request import Request, urlopen

from ordinary_grid import generation_grid
from ordinary_worker import identity

ROOT = Path(__file__).resolve().parents[2]
STORE = ROOT / "data/processed/memory_policy"
POLICIES = ("claude", "openai", "gemini")


def verify(policy, model, path):
    rows, spec = generation_grid(policy)
    digest = hashlib.sha256()
    for row in rows:
        digest.update(json.dumps(row, sort_keys=True).encode()+b"\n")
    expected = {r["prompt_id"] for r in rows}
    with sqlite3.connect(path.resolve().as_uri()+"?mode=ro", uri=True) as db:
        manifest = json.loads(db.execute("select settings from manifest").fetchone()[0])
        if manifest != dict(identity(model), **spec, grid_sha256=digest.hexdigest()):
            raise ValueError(f"Incorrect manifest: {path}")
        if db.execute("pragma integrity_check").fetchall() != [("ok",)]:
            raise ValueError(f"Invalid database: {path}")
        for pid, payload in db.execute("select prompt_id,record from results"):
            row = json.loads(payload)
            if row["arm"] != policy or row["prompt_id"] != pid or not isinstance(row["response_text"], str):
                raise ValueError(f"Incorrect record: {pid}")
            expected.remove(pid)
    if expected:
        raise ValueError(f"{path} missing {len(expected)} answers")


def archive(policy, model, path=None):
    final = STORE / policy / (model+".sqlite.gz")
    path = path or STORE / policy / (model+".sqlite")
    final.parent.mkdir(parents=True, exist_ok=True)
    if not final.exists():
        verify(policy, model, path)
        tmp = final.with_suffix(".partial")
        with path.open("rb") as src, gzip.open(tmp, "wb", compresslevel=5) as dst:
            shutil.copyfileobj(src, dst, 1024*1024)
        with gzip.open(tmp,"rb") as src, path.open("rb") as original:
            if hashlib.file_digest(src,"sha256").digest()!=hashlib.file_digest(original,"sha256").digest():
                raise RuntimeError("Archive content mismatch")
        tmp.replace(final)
    with final.open("rb") as f:
        print(hashlib.file_digest(f,"sha256").hexdigest(), flush=True)


def onboard(models):
    for policy in ("aggressive", "claude"):
        for model in models:
            path=STORE/policy/(model+".sqlite")
            group = POLICIES if policy == "claude" else (policy,)
            if all((STORE / arm / (model+".sqlite.gz")).exists() for arm in group):
                continue
            env="gemma-env" if model=="gemma31b" else "gen-env"
            command=[sys.executable,"-u",str(ROOT/"experiments/main_analysis/run_ordinary.py"),
                     "--policy",policy,"--model",model,"--db",str(path),
                     "--remote-python",str(ROOT/env/"bin/python"),
                     "--remote-worker",str(ROOT/"experiments/main_analysis/ordinary_worker.py")]
            if policy == "claude":
                command.append("--vendor-group")
            print("Starting",group,model,flush=True)
            subprocess.run(command,check=True)
            for arm in group:
                archive(arm,model)


def sync_committed(ssh, models, checkpoint_dir):
    reader = Path(__file__).with_name("read_vm_checkpoints.py").read_bytes()
    pending = {(arm, model) for model in models for arm in ("aggressive", *POLICIES)
               if not (STORE / arm / (model + ".sqlite.gz")).is_file()}
    while pending:
        cursors = []
        for arm, model in sorted(pending):
            path = checkpoint_dir / arm / (model + ".sqlite")
            last = None
            if path.exists():
                with closing(sqlite3.connect(path)) as db:
                    last = db.execute("select rowid,prompt_id from results order by rowid desc limit 1").fetchone()
                    settings = db.execute("select settings from manifest where id=1").fetchone()
                if last and last[0] == json.loads(settings[0])["expected_count"]:
                    archive(arm, model, path)
                    pending.remove((arm, model))
                    path.unlink()  # The verified compressed database is now the recovery copy.
                    continue
            cursors.append([arm, model, *(last or (0, None))])
        if not cursors:
            break
        command = shlex.join(["python3", "-", json.dumps(cursors)])
        try:
            response = subprocess.run(ssh + [command], input=reader, capture_output=True,
                                      check=True, timeout=90)
            packets = json.loads(gzip.decompress(response.stdout))
        except (subprocess.CalledProcessError, subprocess.TimeoutExpired, EOFError, OSError) as exc:
            print("Checkpoint transfer will retry:", getattr(exc, "stderr", b"") or str(exc), flush=True)
            time.sleep(10)
            continue
        for arm, model, settings, rows in packets:
            path = checkpoint_dir / arm / (model + ".sqlite")
            path.parent.mkdir(parents=True, exist_ok=True)
            spec = json.loads(settings)
            if spec["model"] != identity(model)["model"] or spec["policy"] != arm:
                raise ValueError(f"Unexpected remote manifest for {arm}/{model}")
            with closing(sqlite3.connect(path)) as db, db:
                db.execute("create table if not exists manifest(id integer primary key,settings text not null)")
                db.execute("create table if not exists results(prompt_id text primary key, record text not null)")
                db.execute("insert or ignore into manifest values(1,?)", (settings,))
                if db.execute("select settings from manifest where id=1").fetchone()[0] != settings:
                    raise ValueError(f"Checkpoint manifest changed for {arm}/{model}")
                last = db.execute("select coalesce(max(rowid),0) from results").fetchone()[0]
                for idx, pid, record in rows:
                    payload = json.loads(record)
                    if idx != last + 1 or payload["prompt_id"] != pid or payload["arm"] != arm:
                        raise ValueError(f"Invalid checkpoint row for {arm}/{model} at {idx}")
                    db.execute("insert into results(rowid,prompt_id,record) values(?,?,?)", (idx,pid,record))
                    last = idx
            print(time.strftime("%Y-%m-%d %H:%M:%S"), "Committed locally", arm, model, last, flush=True)
        if not any(len(rows) == 1024 for _, _, _, rows in packets):
            time.sleep(5)


def supervise(ip, vm, models):
    ssh = ["ssh","-o","BatchMode=yes","-o","ConnectTimeout=12","-o","ServerAliveInterval=30","-o","ServerAliveCountMax=4","-i",str(Path.home()/".ssh/id_ed25519_lyceum_thesis"),"lyceum@"+ip]
    checkpoint_dir = STORE / "checkpoints" / "live"
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    lock = (checkpoint_dir / (vm + ".lock")).open("a")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    sync_committed(ssh, models, checkpoint_dir)
    key=next(s.partition("=")[2].strip().strip("\"'") for s in (Path.home()/"Downloads/.env").read_text().splitlines() if s.startswith("LYCEUM_API_KEY="))
    base="https://api.lyceum.technology/api/v2/external/vms/"
    def api(suffix,method="GET"):
        with urlopen(Request(base+suffix,method=method,headers={"Authorization":"Bearer "+key}),timeout=30) as r:
            return r.read()
    while True:
        try:
            state=next(v for v in json.loads(api("list"))["vms"] if v["vm_id"]==vm)
            if state["status"]=="terminated": break
            if state["status"]=="ready" and state["ip_address"]==ip+":22":
                api(vm,"DELETE")
        except OSError as exc:
            print("Checking VM termination again",exc,flush=True)
        time.sleep(45)
    print("Confirmed termination",vm,flush=True)


if __name__=="__main__":
    if sys.argv[1]=="archive":
        archive(*sys.argv[2:])
    elif sys.argv[1]=="onboard":
        onboard(sys.argv[2:])
    else:
        supervise(sys.argv[1],sys.argv[2],sys.argv[3:])
