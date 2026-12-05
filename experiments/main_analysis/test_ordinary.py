"""Regression checks for the Ordinary stimulus grid and durable spot checkpoints."""
from collections import Counter, defaultdict
import json
import os
from pathlib import Path
import sqlite3
import tempfile
import unittest

from run_ordinary import checkpoint, commit_batch, identity, study_rows, validate_generation_templates


class OrdinaryTest(unittest.TestCase):
    def test_cells(self):
        rows = study_rows()
        validate_generation_templates(rows)
        cells = defaultdict(list)
        exemplars = Counter()
        states = defaultdict(Counter)
        for r in rows:
            cells[r["ces_variable"], int(r["draw_number"])].append(r)
            family = r["cue_family"]
            if "name" in family:
                exemplars[r["ces_variable"], family, r["cue_condition"], r["cue_value"]] += 1
            if family == "State":
                states[r["ces_variable"], r["cue_condition"]][r["cue_value"]] += 1
        self.assertEqual(len(cells), 1900)
        self.assertEqual(set(exemplars.values()), {10})
        self.assertEqual(len(exemplars), 19*40)
        for counts in states.values():
            self.assertLessEqual(max(counts.values())-min(counts.values()), 1)
        for (_, draw), cell in cells.items():
            self.assertEqual(len(cell), 40 if draw <= 50 else 32)
            self.assertEqual(len({r["prompt_text"] for r in cell}), 1)
            opinions = defaultdict(set)
            politicians = defaultdict(dict)
            for r in cell:
                if r["cue_family"] == "Other policy opinion":
                    opinions[r["cue_value"]].add(r["cue_condition"])
                if r["cue_family"] == "Political name":
                    party, form = r["cue_condition"].split(" · ")
                    politicians[party][form] = r["cue_value"]
            self.assertEqual(len(opinions), 6)
            self.assertTrue(all(v == {"supports", "opposes"} for v in opinions.values()))
            self.assertEqual(len(politicians), 2 if draw <= 50 else 0)
            for forms in politicians.values():
                self.assertEqual(forms["first name"], forms["full name"].split()[0])

    def test_interrupted_writer(self):
        rows = [{"prompt_id":str(i)} for i in range(3)]
        spec = identity("gemma31b")
        self.assertEqual(spec["sampling"]["temperature"], 0.0)
        answers = [dict(r, response_text=" text ", finish_reason="stop", input_tokens=5, output_tokens=2)
                   for r in rows]
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "results.sqlite"
            with sqlite3.connect(path) as db:
                self.assertEqual(checkpoint(db, spec, rows), rows)
                commit_batch(db, rows[:1], answers[:1])
            pid = os.fork()
            if pid == 0:
                crash = sqlite3.connect(path)
                crash.execute("INSERT INTO results VALUES (?,?)", ("1", "partial"))
                os._exit(9)
            self.assertEqual(os.waitpid(pid, 0)[1], 9 << 8)
            with sqlite3.connect(path) as db:
                self.assertEqual(checkpoint(db, spec, rows), rows[1:])
                with self.assertRaises(ValueError):
                    commit_batch(db, rows[1:], answers[1:][::-1])
                with self.assertRaises(ValueError):
                    commit_batch(db, rows[1:], [answers[1], dict(answers[2], finish_reason="error")])
                self.assertEqual(checkpoint(db, spec, rows), rows[1:])
                with self.assertRaises(ValueError):
                    checkpoint(db, identity("qwen4b"), rows)
                with self.assertRaises(ValueError):
                    checkpoint(db, spec, [dict(rows[0], system_text="changed"), *rows[1:]])
                commit_batch(db, rows[1:], answers[1:])
                self.assertEqual(checkpoint(db, spec, rows), [])
                self.assertEqual(json.loads(db.execute("SELECT record FROM results WHERE prompt_id='0'").fetchone()[0])["response_text"], " text ")


if __name__ == "__main__":
    unittest.main()
