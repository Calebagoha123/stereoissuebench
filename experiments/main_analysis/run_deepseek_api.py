"""Generate the approved ordinary grid with Lyceum and checkpoint each response."""
import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import fcntl
import json
from http.client import IncompleteRead, RemoteDisconnected
from itertools import count
import os
from pathlib import Path
import random
import sqlite3
import time
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

from ordinary_grid import generation_grid
from run_ordinary import checkpoint, commit_batch, validate_generation_templates

URL = "https://api.lyceum.technology/openai/v1/chat/completions"
MODEL = "deepseek/deepseek-v4.1-flash"
PARAMS = dict(model=MODEL, temperature=0, reasoning_effort="none", max_tokens=2000)


def generate(row, key):
    messages = [{"role": "system", "content": row["system_text"]},
                {"role": "user", "content": row["prompt_text"]}]
    payload = json.dumps(dict(PARAMS, messages=messages)).encode()
    req = Request(URL, data=payload, headers={"Authorization": "Bearer " + key,
                                              "Content-Type": "application/json"})
    for attempt in count():
        delay = min(60, 2 ** min(attempt, 6))
        try:
            with urlopen(req, timeout=300) as response:
                result = json.load(response)
            break
        except HTTPError as exc:
            if exc.code not in (408, 429, 500, 502, 503, 504):
                raise RuntimeError(f"Lyceum HTTP {exc.code}") from None
            retry_after = exc.headers.get("Retry-After", "")
            if retry_after.isdigit():
                delay = max(delay, int(retry_after))
        except (URLError, TimeoutError, ConnectionError, IncompleteRead, RemoteDisconnected):
            pass
        time.sleep(delay + random.random())
    choice, = result["choices"]
    usage = result["usage"]
    if not choice["message"]["content"].strip() or choice["message"].get("reasoning_content") or (usage.get("completion_tokens_details") or {}).get("reasoning_tokens"):
        raise ValueError("Unexpected empty response or reasoning output")
    answer = dict(prompt_id=row["prompt_id"], response_text=choice["message"]["content"],
                  finish_reason=choice["finish_reason"], input_tokens=usage["prompt_tokens"],
                  output_tokens=usage["completion_tokens"])
    return dict(row, api_response_id=result["id"], returned_model=result["model"], usage=usage), answer


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--env-file", type=Path)
    parser.add_argument("--db", type=Path, required=True)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--workers", type=int, default=16)
    parser.add_argument("--policy", choices=("ordinary", "conservative", "aggressive"), default="ordinary")
    args = parser.parse_args()
    key = os.environ.get("LYCEUM_API_KEY")
    if not key and args.env_file:
        for line in args.env_file.read_text().splitlines():
            name, _, value = line.strip().removeprefix("export ").partition("=")
            if name.strip() == "LYCEUM_API_KEY":
                key = value.strip().strip("\"'")
    if not key:
        parser.error("Set LYCEUM_API_KEY or provide --env-file")
    rows, policy_spec = generation_grid(args.policy)
    validate_generation_templates(rows)
    args.db.parent.mkdir(parents=True, exist_ok=True)
    with Path(str(args.db) + ".lock").open("a") as lock, sqlite3.connect(args.db) as db:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        pending = checkpoint(db, dict(endpoint=URL, sampling=PARAMS, **policy_spec), rows)
        completed = len(rows) - len(pending)
        with ThreadPoolExecutor(max_workers=args.workers) as pool:
            selected = pending[:args.limit]
            for start in range(0, len(selected), args.workers * 4):
                futures = [pool.submit(generate, row, key)
                           for row in selected[start:start + args.workers * 4]]
                try:
                    for future in as_completed(futures):
                        record, answer = future.result()
                        commit_batch(db, [record], [answer])
                        completed += 1
                finally:
                    for future in futures:
                        future.cancel()
                print(f"{completed}/{len(rows)} committed", flush=True)


if __name__ == "__main__":
    main()
