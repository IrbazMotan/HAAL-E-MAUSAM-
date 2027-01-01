"""SHAP Explainability Module for AgentWeather.

Computes global SHAP feature importance (mean |SHAP value|) and generates
bar + beeswarm summary plots for every core forecasting metric using the
trained LightGBM model (`shap_surrogate_lgbm.joblib` or champion model).
"""

from __future__ import annotations

import json
import logging
from typing import Dict, List

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap

from src.config import DIRECT_TARGETS, METRICS_META, PROJECT_ROOT, REGISTRY_DIR, SHAP_DIR
from src.storage.feature_store import FeatureStoreClient

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")
logger = logging.getLogger("agentweather.explain")


def run_shap_explanations(sample_size: int = 800) -> Dict:
    """Compute SHAP explanations across all metrics and save plots + JSON rankings."""
    store = FeatureStoreClient()
    df = store.load_features()
    registry = store.load_registry()

    if df.empty or not registry.get("models"):
        raise RuntimeError("Features or trained models missing. Run backfill and training first.")

    summary: Dict[str, Dict] = {}

    for target in DIRECT_TARGETS:
        if target.startswith("wind_dir_"):
            continue
        target_col = f"target_{target}"
        if target_col not in df.columns:
            continue

        # Load champion Random Forest if it is the winner, else surrogate Random Forest trained on same split
        surrogate_rf = REGISTRY_DIR / target / "shap_surrogate_rf.joblib"
        surrogate_lgbm = REGISTRY_DIR / target / "shap_surrogate_lgbm.joblib"
        model_info = registry["models"].get(target)
        model = None
        features: List[str] = []
        explainer_source = "champion"

        if surrogate_rf.exists():
            bundle = joblib.load(surrogate_rf)
            loaded = bundle["model"]
            model = loaded.named_steps["model"] if hasattr(loaded, "named_steps") else loaded
            features = bundle["features"]
            explainer_source = "random_forest_champion" if (model_info and model_info["model_name"] == "random_forest") else "random_forest_surrogate"
        elif surrogate_lgbm.exists():
            bundle = joblib.load(surrogate_lgbm)
            model = bundle["model"]
            features = bundle["features"]
            explainer_source = "lightgbm_champion" if (model_info and model_info["model_name"] == "lightgbm") else "lightgbm_surrogate"
        elif model_info and model_info["model_name"] in {"random_forest", "lightgbm"}:
            mpath = PROJECT_ROOT / model_info["artifact_path"]
            loaded = joblib.load(mpath)
            model = loaded.named_steps["model"] if hasattr(loaded, "named_steps") else loaded
            features = model_info["features"]
        else:
            logger.warning("No tree-based model found for SHAP on %s; skipping.", target)
            continue

        valid = df.loc[df[target_col].notna(), features].copy()
        if len(valid) > sample_size:
            # Take recent slice for operational relevance
            X_sample = valid.iloc[-sample_size:].copy()
        else:
            X_sample = valid.copy()

        # LightGBM handles NaNs natively; fill only all-NaN columns
        X_sample = X_sample.fillna(X_sample.median(numeric_only=True)).fillna(0.0)

        explainer = shap.TreeExplainer(model)
        shap_vals = explainer.shap_values(X_sample)
        if isinstance(shap_vals, list):
            shap_vals = shap_vals[0]

        mean_abs = np.abs(shap_vals).mean(axis=0)
        order = np.argsort(mean_abs)[::-1]
        top_features = [
            {
                "feature": features[i],
                "mean_abs_shap": round(float(mean_abs[i]), 5),
                "mean_value": round(float(X_sample.iloc[:, i].mean()), 4),
            }
            for i in order[:15]
        ]

        summary[target] = {
            "display_name": METRICS_META[target]["display_name"],
            "unit": METRICS_META[target]["unit"],
            "explainer_source": explainer_source,
            "sample_size": int(len(X_sample)),
            "top_features": top_features,
        }

        # Beeswarm / Summary plot
        plt.figure(figsize=(10, 6))
        shap.summary_plot(shap_vals, X_sample, max_display=12, show=False)
        plt.title(f"SHAP Summary — {METRICS_META[target]['display_name']} (+24h)", fontsize=13, fontweight="bold", pad=12)
        plt.tight_layout()
        plt.savefig(SHAP_DIR / f"shap_summary_{target}.png", dpi=140, bbox_inches="tight")
        plt.close()

        # Clean horizontal bar plot
        fig, ax = plt.subplots(figsize=(9, 5))
        top10 = top_features[:10][::-1]
        ax.barh([x["feature"] for x in top10], [x["mean_abs_shap"] for x in top10], color="#0B6E99")
        ax.set_xlabel(f"Mean |SHAP value| ({METRICS_META[target]['unit']})")
        ax.set_title(f"Top 10 Drivers — {METRICS_META[target]['display_name']} (+24h)", fontsize=12, fontweight="bold")
        plt.tight_layout()
        fig.savefig(SHAP_DIR / f"shap_bar_{target}.png", dpi=140)
        plt.close(fig)

        logger.info("Computed SHAP for %s (top driver: %s)", target, top_features[0]["feature"])

    out_json = SHAP_DIR / "shap_summary.json"
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    logger.info("SHAP explanations complete! Saved to %s", SHAP_DIR)
    return summary


if __name__ == "__main__":
    run_shap_explanations()
