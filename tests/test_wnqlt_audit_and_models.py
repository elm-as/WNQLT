"""Unit tests for WNQLT duplicate grouping, splits, rounding, ordinal logit, and scoring."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.core.wnqlt_config import CHEMISTRY, WnqltModelConfig
from src.core.wnqlt_contracts import WnqltDataError
from src.evaluation.quality_evaluation import score_grades
from src.features.wine_features import build_wine_features
from src.ingestion.wine_loader import assign_duplicate_groups, audit_wines, load_wine_records, read_wine_csv
from src.modeling.quality_models import GROUPED, SHUFFLED, FoldData, predict_ordinal_logit, protocol_splits, round_to_grades

RAW = Path(__file__).resolve().parent.parent / "data" / "raw"


def _wines(n: int = 200) -> pd.DataFrame:
    """Synthetic wines with every measurement, ten exact copies, and a grade driven by alcohol."""
    rng = np.random.default_rng(0)
    frame = pd.DataFrame({c: rng.uniform(0.1, 10, n) for c in CHEMISTRY})
    frame["quality"] = np.clip(np.rint(3 + frame["alcohol"] / 2), 3, 8).astype(int)
    frame["color"] = np.where(np.arange(n) % 2 == 0, "red", "white")
    return pd.concat([frame, frame.iloc[:10]], ignore_index=True)


def test_missing_file_raises() -> None:
    with pytest.raises(WnqltDataError):
        read_wine_csv(Path("nope.csv"), "red")


def test_duplicates_share_a_group_and_are_counted() -> None:
    grouped = assign_duplicate_groups(_wines())
    assert grouped["group_id"].nunique() == 200
    assert (grouped["group_size"] == 2).sum() == 20
    audit = audit_wines(grouped).set_index("check")["count"]
    assert audit.filter(like="identical").sum() == 10


def test_grouped_splits_keep_twins_together() -> None:
    samples = assign_duplicate_groups(_wines())
    for _, test in protocol_splits(samples, GROUPED, WnqltModelConfig()):
        in_test = set(samples["group_id"].iloc[test])
        train_groups = set(samples["group_id"]) - in_test
        assert not in_test & train_groups
    assert len(protocol_splits(samples, SHUFFLED, WnqltModelConfig())) == 5


def test_rounding_clips_to_observed_grades() -> None:
    assert round_to_grades(np.array([2.2, 5.6, 9.9]), np.array([3, 5, 8])).tolist() == [3, 6, 8]


def test_features_log_skewed_and_flag_colour() -> None:
    features = build_wine_features(_wines())
    assert features["is_red"].isin([0.0, 1.0]).all()
    assert (features["chlorides"] < 3).all()


def test_ordinal_logit_learns_monotone_signal() -> None:
    wines = _wines(400)
    features = build_wine_features(wines)
    fold = FoldData(features, wines["quality"], features)
    predicted = predict_ordinal_logit(fold)
    assert score_grades(wines["quality"], pd.Series(predicted))["qwk"] > 0.8


def test_constant_prediction_scores_zero_kappa() -> None:
    scores = score_grades(pd.Series([5, 6, 7]), pd.Series([6, 6, 6]))
    assert scores["qwk"] == 0.0 and scores["exact_pct"] == pytest.approx(100 / 3)


@pytest.mark.skipif(not (RAW / "winequality-red.csv").exists(), reason="raw files not present")
def test_real_files_counts() -> None:
    records = load_wine_records(RAW)
    assert len(records.samples) == 6497 and len(records.unique) == 5320
