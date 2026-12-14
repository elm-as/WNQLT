"""Immutable domain contracts and custom exception for WNQLT."""

from __future__ import annotations

from dataclasses import dataclass

import pandas as pd


class WnqltDataError(ValueError):
    """Raised when a wine file is missing or fails schema checks."""


@dataclass(frozen=True)
class WineRecords:
    """All samples (duplicates kept), the de-duplicated samples, and the audit table."""

    samples: pd.DataFrame
    unique: pd.DataFrame
    audit_df: pd.DataFrame


@dataclass(frozen=True)
class WnqltEvaluationReport:
    """Scores per protocol, cross-colour transfer, confusion matrix, and chemical drivers."""

    scores_df: pd.DataFrame
    transfer_df: pd.DataFrame
    confusion_df: pd.DataFrame
    drivers_df: pd.DataFrame
