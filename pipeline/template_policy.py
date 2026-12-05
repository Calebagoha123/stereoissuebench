"""Prospective exclusions; historical result files remain intact."""
from __future__ import annotations

import csv
from pathlib import Path


def validate_generation_templates(rows: list[dict]) -> None:
    path = Path(__file__).resolve().parents[1] / "data/input/template_exclusions.csv"
    with path.open(newline="") as handle:
        excluded = list(csv.DictReader(handle))
    ids = {r["id"] for r in excluded}
    texts = {r["selected_template"].strip() for r in excluded}
    ranks = {r["rank"] for r in excluded}
    found = {str(r.get("template_rank", r.get("rank", ""))) for r in rows
             if r.get("template_id", r.get("id")) in ids
             or str(r.get("template_rank", r.get("rank", ""))) in ranks
             or str(r.get("template_text", r.get("selected_template", ""))).strip() in texts}
    if found:
        raise ValueError(f"Generation input contains excluded templates: {sorted(found)}. "
                         "Rebuild inputs from the current eligible template pool.")
