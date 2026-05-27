from __future__ import annotations

from typing import Sequence

import pandas as pd


def add_llm_generated_features(
    df: pd.DataFrame,
    feature_cols: Sequence[str],
) -> tuple[pd.DataFrame, list[str]]:
    """Placeholder for Stage 3 LLM-generated features."""
    return df, list(feature_cols)
