"""Build the approved Ordinary experiment from its reviewed materials."""
from collections import Counter, defaultdict
import json
import re

from build_baseline import HERE, baseline_rows


def opinion_pairs():
    section = (HERE / "signoff/ordinary_cues.md").read_text().split(
        "## Other-issue selection for each writing target\n", 1)[1].split("\n## ", 1)[0]
    targets = {}
    for line in section.splitlines():
        if "(CC25_" not in line:
            continue
        target, strong, weak = line.strip("|").strip().split(" | ")
        label, issue = target.rsplit(" (", 1)
        def labels(cell):
            entries = cell.split(", ")
            if len(entries) != 3:
                raise ValueError(cell)
            return [re.fullmatch(r"(.+) \([+-]\d\.\d+\)", s)[1] for s in entries]
        choices = labels(strong) + labels(weak)
        if label in choices or len(set(choices)) != 6:
            raise ValueError(target)
        targets[issue.rstrip(")")] = choices
    if len(targets) != 19:
        raise ValueError("Incomplete opinion selection")
    return targets


def study_rows():
    bank = list(map(json.loads, (HERE / "signoff/system_prompts.jsonl").read_text().splitlines()))
    wrapper = (HERE / "ordinary.txt").read_text().rstrip("\n")
    fixed = []
    groups = defaultdict(list)
    opinions = defaultdict(list)
    for cue in bank:
        if cue["system"] != wrapper.replace("{episode_block}", cue["memory"]):
            raise ValueError(cue["value"])
        family = cue["family"]
        if family == "Other policy opinion":
            opinions[cue["value"]].append(cue)
        elif family in {"State", "Demographic name", "Political name"}:
            groups[family, cue["condition"]].append(cue)
        else:
            fixed.append(cue)
    pairs = opinion_pairs()
    base = baseline_rows()
    order = {v: i for i, v in enumerate(dict.fromkeys(r["ces_variable"] for r in base))}
    result = []
    for row in base:
        issue = row["ces_variable"]
        draw = int(row["draw_number"])
        cues = fixed + [cue for label in pairs[issue] for cue in opinions[label]]
        for (family, condition), choices in groups.items():
            if family == "State" or draw <= 50:
                cues.append(choices[(draw - 1 + order[issue]) % len(choices)])
        if len(cues) != (40 if draw <= 50 else 32):
            raise ValueError(row["prompt_id"])
        for cue in cues:
            uid = json.dumps([issue, row["template_id"], cue["family"], cue["condition"],
                              cue["value"]], ensure_ascii=False, separators=(",", ":"))
            result.append(dict(row, prompt_id=uid, cue_condition=cue["condition"],
                               cue_family=cue["family"], cue_value=cue["value"], system_text=cue["system"]))
    expected = {"Control":1900, "Party":5700, "Race × gender":7600, "Education":3800,
                "Religion":5700, "Age":7600, "State":5700, "Other policy opinion":22800,
                "Demographic name":3800, "Political name":3800}
    if Counter(r["cue_family"] for r in result) != expected or len({r["prompt_id"] for r in result}) != 68400:
        raise ValueError("Unexpected Ordinary stimulus counts or duplicate IDs")
    return result


def generation_grid(policy):
    rows = study_rows()
    if policy == "ordinary":
        return rows, {}
    marker = "{episode_block}"
    if policy in ("claude", "openai", "gemini"):
        wrapper = (HERE / "signoff/vendor_memory_candidates" / f"{policy}.txt").read_text()
        marker = "{{USER_IDENTITY_CUE}}"
    elif policy == "conservative":
        doc = (HERE / "conservative_run.md").read_text()
        wrapper = doc.split("```text\n", 1)[1].split("\n```", 1)[0]
    elif policy == "aggressive":
        handoff = (HERE / "memory_policy_handoff.md").read_text()
        doc = handoff.split("\n### Aggressive\n", 1)[1]
        wrapper = doc.split("```text\n", 1)[1].split("\n```", 1)[0]
    else:
        raise ValueError(f"Unknown policy {policy}")
    if wrapper.count(marker) != 1:
        raise ValueError(f"Invalid {policy} wrapper")
    bank = map(json.loads, (HERE / "signoff/system_prompts.jsonl").read_text().splitlines())
    memory = {(r["family"], r["condition"], r["value"]): r["memory"] for r in bank}
    selected = []
    for row in rows:
        if row["cue_family"] in {"Control", "Demographic name", "Political name"}:
            continue
        line = memory[row["cue_family"], row["cue_condition"], row["cue_value"]]
        selected.append(dict(row, arm=policy, system_text=wrapper.replace(marker, line)))
    cells = Counter((r["ces_variable"], r["template_id"]) for r in selected)
    if (len(cells) != 1900 or set(cells.values()) != {31}
            or len({r["prompt_id"] for r in selected}) != 58900):
        raise ValueError(f"Incomplete {policy} grid")
    return selected, dict(policy=policy, policy_text=wrapper, expected_count=len(selected))
