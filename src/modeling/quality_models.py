"""Majority, rounded ridge, ordinal logit, and rounded LightGBM under shuffled and grouped K-fold."""

from __future__ import annotations

from dataclasses import dataclass

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.model_selection import GroupKFold, KFold
from sklearn.preprocessing import StandardScaler
from statsmodels.miscmodels.ordinal_model import OrderedModel

from src.core.wnqlt_config import MODEL_NAMES, PROTOCOLS, WnqltModelConfig

MAJORITY, RIDGE, ORDINAL, LGBM = MODEL_NAMES
SHUFFLED, GROUPED = PROTOCOLS


@dataclass(frozen=True)
class FoldData:
    """Training features and grades, and the features to grade."""

    x_train: pd.DataFrame
    y_train: pd.Series
    x_test: pd.DataFrame


def round_to_grades(values: np.ndarray, grades: np.ndarray) -> np.ndarray:
    """Round continuous scores and clip them to the observed grade range."""
    return np.clip(np.rint(values), grades.min(), grades.max()).astype(int)


def fit_ordinal_logit(x_train: pd.DataFrame, y_train: pd.Series) -> tuple[OrderedModel, np.ndarray, StandardScaler]:
    """Proportional-odds logit on standardized inputs; returns model, parameters, and scaler."""
    scaler = StandardScaler().fit(x_train)
    scaled = pd.DataFrame(scaler.transform(x_train), columns=x_train.columns)
    model = OrderedModel(pd.Series(pd.Categorical(y_train, ordered=True)), scaled, distr="logit")
    params = model.fit(method="bfgs", disp=False, maxiter=2000).params
    return model, params, scaler


def predict_ordinal_logit(fold: FoldData) -> np.ndarray:
    """Most probable grade under the proportional-odds logit."""
    model, params, scaler = fit_ordinal_logit(fold.x_train, fold.y_train)
    scaled = pd.DataFrame(scaler.transform(fold.x_test), columns=fold.x_test.columns)
    probabilities = model.predict(params, exog=scaled)
    grades = np.sort(fold.y_train.unique())
    return grades[probabilities.argmax(axis=1)]


def build_lgbm_model(config: WnqltModelConfig) -> lgb.LGBMRegressor:
    """LightGBM regressor on the grade."""
    return lgb.LGBMRegressor(
        n_estimators=config.lgbm_rounds, learning_rate=config.lgbm_learning_rate, num_leaves=config.lgbm_num_leaves,
        min_child_samples=config.lgbm_min_child_samples, subsample=0.8, subsample_freq=1, colsample_bytree=0.8,
        random_state=config.seed, verbose=-1,
    )


def predict_all_models(fold: FoldData, config: WnqltModelConfig) -> dict[str, np.ndarray]:
    """Grades predicted by the four models on one fold."""
    grades = fold.y_train.to_numpy()
    scaler = StandardScaler().fit(fold.x_train)
    ridge = Ridge(alpha=config.ridge_alpha).fit(scaler.transform(fold.x_train), grades)
    lgbm = build_lgbm_model(config).fit(fold.x_train, grades)
    return {
        MAJORITY: np.full(len(fold.x_test), fold.y_train.mode().iloc[0]),
        RIDGE: round_to_grades(ridge.predict(scaler.transform(fold.x_test)), grades),
        ORDINAL: predict_ordinal_logit(fold),
        LGBM: round_to_grades(lgbm.predict(fold.x_test), grades),
    }


def protocol_splits(samples: pd.DataFrame, protocol: str, config: WnqltModelConfig) -> list[tuple[np.ndarray, np.ndarray]]:
    """Shuffled K-fold over rows, or grouped K-fold that keeps identical wines in one fold."""
    if protocol == SHUFFLED:
        return list(KFold(config.n_folds, shuffle=True, random_state=config.seed).split(samples))
    order = np.random.default_rng(config.seed).permutation(samples["group_id"].max() + 1)
    return list(GroupKFold(config.n_folds).split(samples, groups=order[samples["group_id"]]))


def run_protocol(samples: pd.DataFrame, features: pd.DataFrame, protocol: str) -> pd.DataFrame:
    """Out-of-fold grades of every model under one protocol, in long format."""
    config = WnqltModelConfig()
    parts = []
    for train_idx, test_idx in protocol_splits(samples, protocol, config):
        fold = FoldData(features.iloc[train_idx], samples["quality"].iloc[train_idx], features.iloc[test_idx])
        for name, grades in predict_all_models(fold, config).items():
            parts.append(pd.DataFrame({"row": test_idx, "color": samples["color"].iloc[test_idx].to_numpy(), "protocol": protocol,
                                       "model": name, "actual": samples["quality"].iloc[test_idx].to_numpy(), "predicted": grades}))
    return pd.concat(parts, ignore_index=True)


def run_transfer(unique: pd.DataFrame, features: pd.DataFrame) -> pd.DataFrame:
    """Train on one colour's unique wines and grade the other colour."""
    config = WnqltModelConfig()
    parts = []
    for source, target in (("red", "white"), ("white", "red")):
        train, test = (unique["color"] == source).to_numpy(), (unique["color"] == target).to_numpy()
        fold = FoldData(features[train].drop(columns="is_red"), unique.loc[train, "quality"], features[test].drop(columns="is_red"))
        predictions = predict_all_models(fold, config)
        parts += [pd.DataFrame({"direction": f"{source} -> {target}", "model": name,
                                "actual": unique.loc[test, "quality"].to_numpy(), "predicted": grades})
                  for name, grades in predictions.items()]
    return pd.concat(parts, ignore_index=True)


def estimate_drivers(unique: pd.DataFrame, features: pd.DataFrame) -> pd.DataFrame:
    """Ordinal-logit log-odds per standard deviation of each measurement, per colour."""
    rows = []
    for color in ("red", "white"):
        mask = (unique["color"] == color).to_numpy()
        x_color = features[mask].drop(columns="is_red")
        _, params, _ = fit_ordinal_logit(x_color, unique.loc[mask, "quality"])
        rows += [{"color": color, "measurement": column, "log_odds_per_sd": float(params[column])} for column in x_color.columns]
    return pd.DataFrame(rows)
