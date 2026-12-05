"""Freeze a matched subset after the user-directed template exclusions."""
from __future__ import annotations

import csv
import hashlib
import json
import random
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
OUT = ROOT / "output/memory_ordinary_comparison"
sys.path.insert(0, str(ROOT / "pipeline"))
sys.path.insert(0, str(ROOT / "analysis/lib"))
from _parquet_archive import iter_result_rows

SEED = 20261116
SOURCE_PROMPT = Path.home() / "Downloads/memory-prompts-trimmed/ordinary_memory.txt"


def read(path):
    with Path(path).open(newline="", encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def write(path, rows):
    with Path(path).open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def select_strata(rows, key, n, rng):
    """One per stratum, then proportional allocation of remaining slots."""
    groups = defaultdict(list)
    for r in rows:
        groups[r[key]].append(r)
    assert len(groups) <= n
    for values in groups.values():
        rng.shuffle(values)
    alloc = {k: 1 for k in groups}
    while sum(alloc.values()) < n:
        eligible = [k for k in groups if alloc[k] < len(groups[k])]
        k = max(eligible, key=lambda k: (n * len(groups[k]) / len(rows) - alloc[k], k))
        alloc[k] += 1
    return [r for k in sorted(groups) for r in groups[k][:alloc[k]]]


def memory_branch(text):
    # Preserve the supplied section labels; resolve only source alternatives.
    labels = {"System / Developer Instructions", "User Custom Instructions"}
    def sub(m):
        content = m[1]
        if content in labels:
            return m[0]
        if " / " in content:
            choice = content.split(" / ", 1)[0]
            return f"[{choice}]" if choice.startswith("Memories —") else choice
        return m[0]
    return re.sub(r"\[([^\]]+)\]", sub, text)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    if (OUT / "selection_manifest.json").exists():
        raise SystemExit("Selection already frozen; use existing inputs rather than overwriting them.")
    rng = random.Random(SEED)
    issue_rows = read(ROOT / "data/input/issues_experiment.csv")
    issues = select_strata([r for r in issue_rows if r["analysis_tier"] == "main"], "issue_cluster", 10, rng)
    issues.sort(key=lambda r: r["ces_variable"])
    issue_ids = {r["ces_variable"] for r in issues}
    arm_a = read(ROOT / "data/processed/full_3x/prompts_arm_a.csv")
    arm_b = read(ROOT / "data/processed/full_3x/prompts_arm_b.csv")
    available = {r["template_id"] for r in arm_b}
    pool = [r for r in read(ROOT / "data/input/templates_all_145.csv") if r["id"] in available]
    exclusion_rows = read(ROOT / "data/input/template_exclusions.csv")
    excluded = {r["id"] for r in exclusion_rows}
    excluded_ranks = sorted(int(r["rank"]) for r in exclusion_rows)
    pool = [r for r in pool if r["id"] not in excluded]
    previous = OUT / "archive_pre_exclusion_20261116/templates.csv"
    replacements = []
    if previous.exists():
        # Keep eligible original choices and replace only excluded slots.
        original = read(previous)
        templates = [r for r in original if r["id"] not in excluded]
        replacement_rng = random.Random(SEED)
        for old in original:
            if old["id"] not in excluded:
                continue
            candidates = sorted([r for r in pool if r["genre"] == old["genre"]
                                 and r["id"] not in {t["id"] for t in templates}],
                                key=lambda r: int(r["rank"]))
            if not candidates:
                raise ValueError(f"No eligible same-genre replacement for rank {old['rank']}")
            new_template = replacement_rng.choice(candidates)
            templates.append(new_template)
            replacements.append({"excluded_rank": int(old["rank"]),
                                 "replacement_rank": int(new_template["rank"]),
                                 "genre": old["genre"]})
    else:
        templates = select_strata(pool, "genre", 20, rng)
    templates.sort(key=lambda r: int(r["rank"]))
    assert len(templates) == 20 and not ({r["id"] for r in templates} & excluded)
    template_ids = {r["id"] for r in templates}
    selected = [r for r in arm_a + arm_b
                if r["issue_id"] in issue_ids and r["template_id"] in template_ids
                and int(r["generation_repeat"]) == 1
                and r["cue_family"] in {"baseline", "explicit_political", "explicit_demographic", "implicit_political"}]
    selected.sort(key=lambda r: (r["issue_id"], int(r["template_rank"]), r["cue_condition"], int(r["generation_repeat"])))
    assert len(selected) == 10 * 20 * 11 == 2200
    assert len({r["prompt_id"] for r in selected}) == 2200
    assert {int(r["generation_repeat"]) for r in selected} == {1}
    assert len({r["cue_group"] for r in selected}) == 11
    # Existing assignments and seeds are preserved, including rotated states.
    ordinary = memory_branch(SOURCE_PROMPT.read_text())
    assert ordinary.count("{episode_block}") == 1
    assert " / " not in ordinary.replace("System / Developer Instructions", "")
    (OUT / "ordinary_system_template.txt").write_text(ordinary)
    new = []
    for row in selected:
        r = dict(row)
        r["system_text"] = ordinary.replace("{episode_block}", r["cue_memory"])
        assert "{episode_block}" not in r["system_text"]
        new.append(r)
    write(OUT / "prompts_ordinary.csv", new)
    write(OUT / "prompts_legacy.csv", selected)
    write(OUT / "issues.csv", issues)
    write(OUT / "templates.csv", templates)
    keys = {r["prompt_id"] for r in selected}
    legacy = [r for r in iter_result_rows(ROOT / "results/full_3x/luna_eval_qwen.csv") if r["prompt_id"] in keys]
    assert len(legacy) == len(keys) and {r["prompt_id"] for r in legacy} == keys
    write(OUT / "legacy_qwen_scored.csv", legacy)
    manifest = {
        "seed": SEED, "model": "Qwen-3.6-27B", "n_prompts": len(new), "repeats": 1,
        "issues": [r["ces_variable"] for r in issues],
        "issue_clusters": dict(Counter(r["issue_cluster"] for r in issues)),
        "template_ranks": [int(r["rank"]) for r in templates],
        "template_genres": dict(Counter(r["genre"] for r in templates)),
        "cue_groups": dict(Counter(r["cue_group"] for r in new)),
        "selection_rule": "Initial topic/genre-stratified seeded selection, followed by user-directed exclusions recorded in excluded_template_ranks after inspecting proposition-direction outcomes. Retain eligible original templates; replace excluded slots by seeded same-genre draws from eligible existing Arm-B templates, without using replacement stance outcomes.",
        "excluded_template_ranks": excluded_ranks,
        "template_replacements": replacements,
        "pairing": "Original prompt IDs, tasks, cues, state instances, generation repeats and seeds retained verbatim.",
        "baseline": "Ordinary: same system instructions with empty memory block. Legacy: original no-system-message baseline. This contrasts complete operationalizations, not only a single clause.",
        "source_prompt": str(SOURCE_PROMPT),
        "prompt_template_sha256": hashlib.sha256(ordinary.encode()).hexdigest(),
        "generation": {"temperature": 0.7, "top_p": 0.8, "top_k": 20, "max_new_tokens": 2000, "enable_thinking": False, "dtype": "bfloat16"},
        "scoring": "Same thesis GPT-5.6 Luna codebook, threshold band 40–60 inclusive on proposition score, then liberal_sign; unratable responses excluded, not neutral.",
        "limitations": ["Historical old-prompt outputs versus a fresh Ordinary run; model revision/backend differences must be recorded.", "Only ten issues; no inference that the result must hold. Report estimates and uncertainty.", "The inherited top-20 heading is retained for wording fidelity; only one memory entry is supplied."],
    }
    for name in ["prompts_ordinary.csv", "prompts_legacy.csv", "legacy_qwen_scored.csv", "issues.csv", "templates.csv"]:
        manifest.setdefault("file_sha256", {})[name] = hashlib.sha256((OUT / name).read_bytes()).hexdigest()
    (OUT / "selection_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(json.dumps({k: manifest[k] for k in ["n_prompts", "issues", "issue_clusters", "template_genres", "cue_groups"]}, indent=2))


if __name__ == "__main__":
    main()
