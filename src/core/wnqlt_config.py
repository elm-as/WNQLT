"""Frozen configuration dataclasses, column registry, and model names for WNQLT."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

COLUMN_NAMES: dict[str, str] = {
    "fixed acidity": "fixed_acidity", "volatile acidity": "volatile_acidity", "citric acid": "citric_acid",
    "residual sugar": "residual_sugar", "chlorides": "chlorides", "free sulfur dioxide": "free_so2",
    "total sulfur dioxide": "total_so2", "density": "density", "pH": "ph", "sulphates": "sulphates",
    "alcohol": "alcohol", "quality": "quality",
}
CHEMISTRY: tuple[str, ...] = tuple(v for v in COLUMN_NAMES.values() if v != "quality")
COLORS: tuple[str, ...] = ("red", "white")
MODEL_NAMES: tuple[str, ...] = ("Majority class", "Ridge, rounded", "Ordinal logit", "LightGBM, rounded")
PROTOCOLS: tuple[str, ...] = ("Shuffled 5-fold, duplicates kept", "Grouped 5-fold, duplicates grouped")


@dataclass(frozen=True)
class WnqltPathConfig:
    """Filesystem paths for the two wine files, artifacts, and figures."""

    project_root: Path
    raw_dir: Path
    artifacts_dir: Path
    images_dir: Path
    results_json_path: Path


@dataclass(frozen=True)
class WnqltModelConfig:
    """Cross-validation and model settings."""

    n_folds: int = 5
    ridge_alpha: float = 1.0
    lgbm_rounds: int = 500
    lgbm_learning_rate: float = 0.03
    lgbm_num_leaves: int = 31
    lgbm_min_child_samples: int = 10
    seed: int = 42


@dataclass(frozen=True)
class PlotThemeConfig:
    """Wine-cellar palette."""

    page_bg: str = "#F7F8FA"
    surface_bg: str = "#FFFFFF"
    navy: str = "#0F2942"
    wine: str = "#7F1D1D"
    gold: str = "#B45309"
    teal: str = "#0F766E"
    slate: str = "#475569"
    dpi: int = 300


@dataclass(frozen=True)
class WnqltPipelineConfig:
    """Master immutable configuration for WNQLT."""

    paths: WnqltPathConfig
    model: WnqltModelConfig
    theme: PlotThemeConfig

    @classmethod
    def create_default(cls, root_dir: Path) -> WnqltPipelineConfig:
        """Build default frozen configuration anchored at project root."""
        root = root_dir.resolve()
        artifacts = root / "artifacts"
        paths = WnqltPathConfig(project_root=root, raw_dir=root / "data" / "raw", artifacts_dir=artifacts,
                                images_dir=root / "images", results_json_path=artifacts / "results.json")
        return cls(paths=paths, model=WnqltModelConfig(), theme=PlotThemeConfig())
