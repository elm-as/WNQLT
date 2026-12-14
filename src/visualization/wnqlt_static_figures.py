"""Static 300 DPI figures: protocol gap, confusion matrix, and chemical drivers per colour."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from src.core.wnqlt_config import MODEL_NAMES, PROTOCOLS, PlotThemeConfig
from src.core.wnqlt_contracts import WnqltEvaluationReport

FIGURE_FILES: tuple[str, ...] = ("wnqlt_protocol_gap.png", "wnqlt_confusion_matrix.png", "wnqlt_chemical_drivers.png")


def _style_axis(axis, theme: PlotThemeConfig) -> None:
    """Shared axis styling."""
    axis.set_facecolor(theme.surface_bg)
    axis.grid(axis="x", color="#E2E8F0", linewidth=0.8)
    axis.spines[["top", "right"]].set_visible(False)


def plot_protocol_gap(report: WnqltEvaluationReport, theme: PlotThemeConfig) -> plt.Figure:
    """QWK per model, shuffled vs grouped K-fold, on all wines and on wines with a twin."""
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8), facecolor=theme.page_bg, sharex=True)
    models = [m for m in MODEL_NAMES if m != "Majority class"]
    for axis, (subset, group) in zip(axes, report.scores_df.groupby("subset")):
        pivot = group.pivot(index="model", columns="protocol", values="qwk").loc[models]
        for offset, (protocol, color) in zip((-0.2, 0.2), zip(PROTOCOLS, (theme.slate, theme.wine))):
            bars = axis.barh([i + offset for i in range(len(models))], pivot[protocol], height=0.38, color=color, label=protocol)
            axis.bar_label(bars, fmt="%.3f", fontsize=8, padding=2)
        axis.set_yticks(range(len(models)), models)
        axis.set_title(subset, loc="left", fontweight="bold", color=theme.navy)
        axis.set_xlabel("Quadratic-weighted kappa (higher is better)")
        _style_axis(axis, theme)
    axes[0].set_xlim(0, 1.0)
    axes[0].legend(frameon=False, loc="lower right")
    return fig


def plot_confusion(report: WnqltEvaluationReport, theme: PlotThemeConfig) -> plt.Figure:
    """Row-normalized confusion matrix of the best model, grouped protocol."""
    table = report.confusion_df
    fig, axis = plt.subplots(figsize=(7, 5.5), facecolor=theme.page_bg)
    axis.imshow(table.to_numpy(), cmap="Reds", vmin=0, vmax=100)
    for i, row in enumerate(table.to_numpy()):
        for j, value in enumerate(row):
            axis.text(j, i, f"{value:.0f}", ha="center", va="center", fontsize=9, color="white" if value > 55 else theme.navy)
    axis.set_xticks(range(table.shape[1]), table.columns)
    axis.set_yticks(range(table.shape[0]), table.index)
    axis.set_xlabel("Predicted grade")
    axis.set_ylabel("Grade given by the tasters")
    axis.set_title("% of each grade, best model, grouped 5-fold", loc="left", fontweight="bold", color=theme.navy)
    return fig


def plot_drivers(report: WnqltEvaluationReport, theme: PlotThemeConfig) -> plt.Figure:
    """Ordinal-logit log-odds per standard deviation, red vs white."""
    pivot = report.drivers_df.pivot(index="measurement", columns="color", values="log_odds_per_sd")
    pivot = pivot.loc[pivot.abs().max(axis=1).sort_values().index]
    fig, axis = plt.subplots(figsize=(10, 6), facecolor=theme.page_bg)
    pivot.plot.barh(ax=axis, color=[theme.wine, theme.gold], width=0.75)
    axis.axvline(0, color=theme.slate, linewidth=0.8)
    axis.set_xlabel("Change in log-odds of a higher grade per standard deviation")
    axis.set_ylabel("")
    axis.set_title("What the chemistry says about the grade", loc="left", fontweight="bold", color=theme.navy)
    axis.legend(frameon=False, loc="lower right")
    _style_axis(axis, theme)
    return fig


def render_wnqlt_figures(report: WnqltEvaluationReport, images_dir: Path, theme: PlotThemeConfig) -> list[Path]:
    """Write the three figures and return their paths."""
    images_dir.mkdir(parents=True, exist_ok=True)
    paths = []
    for name, builder in zip(FIGURE_FILES, (plot_protocol_gap, plot_confusion, plot_drivers)):
        fig = builder(report, theme)
        fig.tight_layout()
        fig.savefig(images_dir / name, dpi=theme.dpi, facecolor=fig.get_facecolor())
        plt.close(fig)
        paths.append(images_dir / name)
    return paths
