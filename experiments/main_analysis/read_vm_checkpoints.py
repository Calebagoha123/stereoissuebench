"""Read a bounded slice of every active generation database on a study VM."""
from contextlib import closing
import gzip
import json
from pathlib import Path
import sqlite3
import sys


def read(study, cursors):
    packets = []
    for arm, model, cursor, anchor in cursors:
        path = study / arm / (model + ".sqlite")
        if not path.is_file():
            continue
        with closing(sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True)) as db:
            db.execute("begin")
            if not db.execute("select 1 from sqlite_master where name='results'").fetchone():
                continue
            manifest = db.execute("select settings from manifest where id=1").fetchone()
            if not manifest:
                continue
            if cursor and db.execute("select prompt_id from results where rowid=?", (cursor,)).fetchone() != (anchor,):
                raise ValueError(f"{arm}/{model}: restore the local checkpoint before continuing on this VM")
            rows = db.execute("select rowid,prompt_id,record from results where rowid>? order by rowid limit 1024",
                              (cursor,)).fetchall()
            if rows:
                packets.append((arm, model, manifest[0], rows))
    return packets


if __name__ == "__main__":
    packets = read(Path("study/data/processed/memory_policy"), json.loads(sys.argv[1]))
    sys.stdout.buffer.write(gzip.compress(json.dumps(packets, ensure_ascii=False).encode(), 1))
