"""Read published StereoIssueBench score partitions without a database."""
import os
from pathlib import Path

import pandas as pd

ARMS = ("ordinary", "conservative", "aggressive", "claude", "openai", "gemini")
MODELS = ("qwen4b", "qwen9b", "qwen27b", "mistral24b", "gemma31b", "deepseek",
          "gpt-6-luna", "claude-haiku-5.5", "gemini-3.1-flash-lite")
DEFAULT_ROOT = Path.home() / "StereoIssueBench-Parquet" / "study"


def read_scores(arm, models=None):
    """Load named partitions from a local Hugging Face dataset checkout."""
    root = Path(os.environ.get("PPB_STUDY_DATA_ROOT", DEFAULT_ROOT)).expanduser()
    models = MODELS if models is None else tuple(models)
    if arm not in ARMS or not models or not set(models) <= set(MODELS):
        raise ValueError(f"Unknown score selection: {arm}, {models}")
    return pd.concat([pd.read_parquet(root / "scores" / arm / f"{model}.parquet")
                      for model in models], ignore_index=True)
