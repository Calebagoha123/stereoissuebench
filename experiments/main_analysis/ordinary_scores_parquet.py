"""Projected Parquet input for read-only ordinary-run analysis."""
import json
import os
from pathlib import Path

import pandas as pd

from study_scores import DEFAULT_ROOT, MODELS, read_scores

SCORE_COLUMNS = ["model", "prompt_id", "status", "score"]
PROMPT_COLUMNS = ["issue", "template", "family", "condition", "value"]
DEFAULT_SCORES = (
    Path.home() / "StereoIssueBench-Parquet" / "hf-ordinary"
    / "ordinary-glm-stance-scores.parquet"
)


def read_ordinary_scores():
    override = os.environ.get("PPB_ORDINARY_SCORES_PARQUET")
    study_root = Path(os.environ.get("PPB_STUDY_DATA_ROOT", DEFAULT_ROOT)).expanduser()
    if not override and ("PPB_STUDY_DATA_ROOT" in os.environ or (study_root / "scores").exists()):
        return read_scores("ordinary", MODELS[:6])
    path = Path(override or DEFAULT_SCORES).expanduser()
    if not path.is_file():
        raise FileNotFoundError(
            f"Ordinary score Parquet not found at {path}. Set "
            "PPB_ORDINARY_SCORES_PARQUET to the local ordinary-glm-stance.parquet file."
        )
    return pd.read_parquet(path, columns=SCORE_COLUMNS, engine="pyarrow")


def ordinary_scores_with_prompt_fields():
    scores = read_ordinary_scores()
    ids = scores.prompt_id.unique()
    prompts = pd.DataFrame([json.loads(i) for i in ids], index=ids, columns=PROMPT_COLUMNS)
    return scores.join(prompts, on="prompt_id", validate="many_to_one")
