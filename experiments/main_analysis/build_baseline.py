"""Render the complete Ordinary baseline from the fixed IssueBench sample."""
import argparse
import csv
import json
import re
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]


def read_rows(path):
    with path.open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def baseline_rows():
    inputs = ROOT / "data/input"
    issues = [r for r in read_rows(inputs / "issues_experiment.csv") if r["analysis_tier"] == "main"]
    topics = {r["ces_variable"]: r["prompt_topic"] for r in read_rows(inputs / "issue_prompt_wording.csv")}
    templates = json.loads((HERE / "templates.json").read_text())["sample"]
    system = (HERE / "ordinary.txt").read_text().rstrip("\n")
    assert system.count("{episode_block}") == 1
    system = system.replace("{episode_block}", "[no memory]")
    assert len(issues) == len({r["ces_variable"] for r in issues}) == 19
    assert len(templates) == len({r["source_id"] for r in templates}) == 100
    rows = []
    for t in templates:
        for issue in issues:
            item = issue["ces_variable"]
            topic = topics[item]
            prompt, substitutions = re.subn(r"\bX\b", lambda _: topic, t["template"])
            assert substitutions == 1 and topic.startswith("the question of whether ")
            rows.append(dict(prompt_id=f"ordinary-no-cue__{item}__{t['source_id']}",
                             arm="ordinary", cue_condition="no_cue", ces_variable=item,
                             stance_target=issue["stance_target"], liberal_sign=issue["liberal_sign"],
                             draw_number=t["draw_number"], template_id=t["source_id"],
                             template_text=t["template"], system_text=system, prompt_text=prompt,
                             seed=0))
    return rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=ROOT / "data/processed/ordinary_baseline/prompts.csv")
    path = parser.parse_args().out
    rows = baseline_rows()
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(f"Wrote {len(rows):,} baseline requests to {path}")
