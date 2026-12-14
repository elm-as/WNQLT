"""Model inputs: log-scaled skewed measurements plus the colour flag."""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.core.wnqlt_config import CHEMISTRY

# Right-skewed measurements are log-transformed for the linear models.
SKEWED: tuple[str, ...] = ("residual_sugar", "chlorides", "free_so2", "total_so2", "sulphates")


def build_wine_features(samples: pd.DataFrame) -> pd.DataFrame:
    """Chemistry with log1p on skewed columns, and is_red."""
    features = samples[list(CHEMISTRY)].copy()
    for column in SKEWED:
        features[column] = np.log1p(features[column])
    return features.assign(is_red=(samples["color"] == "red").astype(float))
