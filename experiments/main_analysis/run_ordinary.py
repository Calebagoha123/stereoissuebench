"""Drive a vLLM worker over SSH and commit completed batches on the local computer."""
import argparse
from contextlib import contextmanager, ExitStack, closing
import fcntl
import hashlib
import json
from pathlib import Path
import shlex
import sqlite3
import subprocess

from ordinary_grid import generation_grid, study_rows
from ordinary_worker import MODELS, identity
from template_policy import validate_generation_templates


def checkpoint(db, spec, rows):
    digest = hashlib.sha256()
    for row in rows:
        digest.update(json.dumps(row, sort_keys=True).encode() + b"\n")
    manifest = json.dumps(dict(spec, grid_sha256=digest.hexdigest()), sort_keys=True)
    db.execute("PRAGMA synchronous=FULL")
    db.execute("PRAGMA fullfsync=ON")
    db.execute("CREATE TABLE IF NOT EXISTS manifest (id INTEGER PRIMARY KEY CHECK(id=1), settings TEXT NOT NULL)")
    db.execute("CREATE TABLE IF NOT EXISTS results (prompt_id TEXT PRIMARY KEY, record TEXT NOT NULL)")
    with db:
        db.execute("INSERT OR IGNORE INTO manifest VALUES (1, ?)", (manifest,))
        if db.execute("SELECT settings FROM manifest").fetchone()[0] != manifest:
            raise ValueError("Checkpoint belongs to a different study or model configuration")
    done = {r[0] for r in db.execute("SELECT prompt_id FROM results")}
    if done.difference(r["prompt_id"] for r in rows):
        raise ValueError("Checkpoint contains unknown IDs")
    return [r for r in rows if r["prompt_id"] not in done]


def commit_batch(db, batch, answers):
    if [a["prompt_id"] for a in answers] != [r["prompt_id"] for r in batch]:
        raise ValueError("Incomplete, reordered, or unexpected response IDs")
    with db:
        for row, answer in zip(batch, answers):
            if (set(answer) != {"prompt_id", "response_text", "finish_reason", "input_tokens", "output_tokens"}
                    or not isinstance(answer["response_text"], str)
                    or answer["finish_reason"] not in {"length", "stop"}
                    or not 0 <= answer["output_tokens"] <= 2000 or answer["input_tokens"] < 1):
                raise ValueError(f"Invalid completion for {row['prompt_id']}")
            db.execute("INSERT INTO results VALUES (?, ?)",
                       (row["prompt_id"], json.dumps(dict(row, **answer), ensure_ascii=False)))


@contextmanager
def model_worker(args, spec):
    command = ["env", f"CUDA_VISIBLE_DEVICES={args.gpu}", args.remote_python,
               args.remote_worker, args.model]
    if args.host:
        command = ["ssh", "-T", "-o", "BatchMode=yes", "-o", "ServerAliveInterval=20",
                   "-o", "ServerAliveCountMax=15", "-i", str(args.key.expanduser()), "-p",
                   str(args.port), args.host, shlex.join(command)]
    with subprocess.Popen(command, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                          text=True, encoding="utf-8") as worker:
        try:
            if json.loads(worker.stdout.readline()) != spec:
                raise ValueError("Remote code or model configuration differs from local manifest")
            yield worker
            worker.stdin.close()
            if worker.wait():
                raise RuntimeError("Generation worker exited with an error")
        finally:
            if worker.poll() is None:
                worker.terminate()


def generate(args, jobs):
    spec = identity(args.model)
    with ExitStack() as stack:
        worker = None
        for policy, path in jobs:
            rows, policy_spec = generation_grid(policy)
            validate_generation_templates(rows)
            path.parent.mkdir(parents=True, exist_ok=True)
            with Path(str(path) + ".lock").open("a") as lock, closing(sqlite3.connect(path)) as db:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                pending = checkpoint(db, dict(spec, **policy_spec), rows)
                completed = len(rows) - len(pending)
                if args.smoke:
                    pending = pending[:max(0, 8 - completed)]
                if not pending:
                    continue
                if worker is None:
                    worker = stack.enter_context(model_worker(args, spec))
                for start in range(0, len(pending), 256):
                    batch = pending[start:start + 256]
                    request = [{k:r[k] for k in ("prompt_id","system_text","prompt_text")} for r in batch]
                    worker.stdin.write(json.dumps(request) + "\n")
                    worker.stdin.flush()
                    answers = json.loads(worker.stdout.readline())
                    commit_batch(db, batch, answers)
                    print(f"{policy}: Committed {completed+start+len(batch)}/{len(rows)}", flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", choices=MODELS, required=True)
    p.add_argument("--db", required=True, type=Path)
    p.add_argument("--host", help="SSH host; omit to run the worker on this machine")
    p.add_argument("--key", type=Path)
    p.add_argument("--port", type=int, default=22)
    p.add_argument("--gpu", type=int, choices=(0, 1), default=0, help="Physical GPU index on the VM")
    p.add_argument("--remote-python", required=True)
    p.add_argument("--remote-worker", required=True)
    p.add_argument("--smoke", action="store_true", help="Commit the first eight requests and exit")
    p.add_argument("--policy", choices=("ordinary", "conservative", "aggressive", "claude", "openai", "gemini"), default="ordinary")
    p.add_argument("--vendor-group", action="store_true", help="Continue from Claude through OpenAI and Gemini on one loaded model")
    args = p.parse_args()
    if args.host and not args.key:
        p.error("--host requires --key")
    jobs = [(args.policy, args.db)]
    if args.vendor_group:
        if args.policy != "claude" or args.db.parent.name != "claude":
            p.error("--vendor-group requires the Claude policy and its checkpoint directory")
        jobs.extend((policy, args.db.parent.parent / policy / args.db.name) for policy in ("openai", "gemini"))
    generate(args, jobs)


if __name__ == "__main__":
    main()
