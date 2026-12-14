"""End-to-end CLI orchestrator for WNQLT: duplicate audit, ordinal grade models, protocol gap, and colour transfer."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from src.core.wnqlt_config import PROTOCOLS, WnqltPipelineConfig
from src.core.wnqlt_contracts import WnqltEvaluationReport
from src.evaluation.quality_evaluation import build_wnqlt_evaluation_report, pick_best_model
from src.features.wine_features import build_wine_features
from src.ingestion.wine_loader import load_wine_records
from src.modeling.quality_models import GROUPED, SHUFFLED, estimate_drivers, run_protocol, run_transfer
from src.visualization.wnqlt_static_figures import FIGURE_FILES, render_wnqlt_figures


def _score(report: WnqltEvaluationReport, key: tuple[str, str, str]) -> float:
    """QWK of one (subset, protocol, model)."""
    subset, protocol, model = key
    table = report.scores_df
    row = table[(table["subset"] == subset) & (table["protocol"] == protocol) & (table["model"] == model)]
    return round(float(row["qwk"].iloc[0]), 4)


def _primary_kpis(report: WnqltEvaluationReport, records) -> dict:
    """Headline numbers quoted in the README and the hub."""
    best = pick_best_model(report.scores_df)
    transfer = report.transfer_df[report.transfer_df["model"] == best].set_index("direction")["qwk"]
    drivers = report.drivers_df.sort_values("abs_effect", ascending=False).groupby("color")["measurement"].first()
    return {
        "best_model": best,
        "duplicate_share_pct": round(100 * float((records.samples["group_size"] > 1).mean()), 1),
        "qwk_shuffled_all": _score(report, ("All wines", SHUFFLED, best)),
        "qwk_grouped_all": _score(report, ("All wines", GROUPED, best)),
        "qwk_shuffled_twins": _score(report, ("Wines with an identical twin", SHUFFLED, best)),
        "qwk_grouped_twins": _score(report, ("Wines with an identical twin", GROUPED, best)),
        "qwk_red_to_white": round(float(transfer["red -> white"]), 4),
        "qwk_white_to_red": round(float(transfer["white -> red"]), 4),
        "top_driver_red": drivers["red"],
        "top_driver_white": drivers["white"],
    }


def _records(table: pd.DataFrame) -> list[dict]:
    """JSON-ready rows with rounded floats."""
    return json.loads(table.round(4).to_json(orient="records"))


def execute_wnqlt_pipeline(root_dir: Path) -> dict:
    """Run the full pipeline, write results.json and figures, and return the results dictionary."""
    config = WnqltPipelineConfig.create_default(root_dir)
    records = load_wine_records(config.paths.raw_dir)
    features = build_wine_features(records.samples)
    unique_features = build_wine_features(records.unique)
    predictions = pd.concat([run_protocol(records.samples, features, protocol) for protocol in PROTOCOLS], ignore_index=True)
    extras = (run_transfer(records.unique, unique_features), estimate_drivers(records.unique, unique_features))
    report = build_wnqlt_evaluation_report(predictions, records.samples["group_size"], extras)
    results = {
        "dataset": {"wines": len(records.samples), "unique_wines": len(records.unique),
                    "red": int((records.samples["color"] == "red").sum()), "white": int((records.samples["color"] == "white").sum())},
        "audit": _records(records.audit_df),
        "kpis": _primary_kpis(report, records),
        "scores": _records(report.scores_df),
        "transfer": _records(report.transfer_df),
        "drivers": _records(report.drivers_df),
        "confusion": _records(report.confusion_df.reset_index()),
    }
    config.paths.artifacts_dir.mkdir(parents=True, exist_ok=True)
    config.paths.results_json_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
    render_wnqlt_figures(report, config.paths.images_dir, config.theme)
    return results


if __name__ == "__main__":
    output = execute_wnqlt_pipeline(Path(__file__).parent)
    print(json.dumps({"audit": output["audit"], "kpis": output["kpis"]}, indent=2))
    print("Figures:", ", ".join(FIGURE_FILES))
