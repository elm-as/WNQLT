"""Quadratic-weighted kappa, MAE, and accuracy per protocol, transfer scores, and the confusion matrix."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import cohen_kappa_score

from src.core.wnqlt_contracts import WnqltEvaluationReport
from src.modeling.quality_models import GROUPED


def score_grades(actual: pd.Series, predicted: pd.Series) -> pd.Series:
    """QWK, MAE, exact accuracy, and accuracy within one grade."""
    errors = (actual - predicted).abs()
    kappa = cohen_kappa_score(actual, predicted, weights="quadratic") if predicted.nunique() > 1 else 0.0
    return pd.Series({"qwk": float(kappa), "mae": float(errors.mean()), "exact_pct": 100 * float((errors == 0).mean()),
                      "within_one_pct": 100 * float((errors <= 1).mean()), "n": len(actual)})


def build_score_table(predictions: pd.DataFrame, group_size: pd.Series) -> pd.DataFrame:
    """Scores per protocol and model, on all rows and on rows that have an identical twin."""
    has_twin = group_size.to_numpy()[predictions["row"].to_numpy()] > 1
    tagged = pd.concat([predictions.assign(subset="All wines"), predictions[has_twin].assign(subset="Wines with an identical twin")])
    table = tagged.groupby(["subset", "protocol", "model"]).apply(
        lambda g: score_grades(g["actual"], g["predicted"]), include_groups=False)
    return table.reset_index()


def build_transfer_table(transfer: pd.DataFrame) -> pd.DataFrame:
    """Scores when a model trained on one colour grades the other."""
    table = transfer.groupby(["direction", "model"]).apply(lambda g: score_grades(g["actual"], g["predicted"]), include_groups=False)
    return table.reset_index()


def build_confusion_table(predictions: pd.DataFrame, model: str) -> pd.DataFrame:
    """Share of each actual grade predicted as each grade, grouped protocol."""
    chosen = predictions[(predictions["protocol"] == GROUPED) & (predictions["model"] == model)]
    counts = pd.crosstab(chosen["actual"], chosen["predicted"])
    return (100 * counts.div(counts.sum(axis=1), axis=0)).round(1)


def pick_best_model(scores: pd.DataFrame) -> str:
    """Model with the highest QWK on all wines under the grouped protocol."""
    grouped = scores[(scores["subset"] == "All wines") & (scores["protocol"] == GROUPED)]
    return str(grouped.sort_values("qwk", ascending=False)["model"].iloc[0])


def build_wnqlt_evaluation_report(predictions: pd.DataFrame, group_size: pd.Series, extras: tuple[pd.DataFrame, pd.DataFrame]) -> WnqltEvaluationReport:
    """Assemble scores, transfer, confusion matrix of the best model, and drivers."""
    transfer, drivers = extras
    scores = build_score_table(predictions, group_size)
    confusion = build_confusion_table(predictions, pick_best_model(scores))
    return WnqltEvaluationReport(scores_df=scores, transfer_df=build_transfer_table(transfer),
                                 confusion_df=confusion, drivers_df=drivers.assign(abs_effect=np.abs(drivers["log_odds_per_sd"])))
