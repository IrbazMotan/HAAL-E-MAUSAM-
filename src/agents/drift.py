"""Data Drift & Model Drift Detection Pipeline for AgentWeather Drift Agent.

1. **Data Drift** (compares recent live features against training reference distributions):
   - **PSI (Population Stability Index)** across 10 quantile bins (`>= 0.25` triggers drift)
   - **2-sample Kolmogorov–Smirnov (KS) statistic** (`ks_stat >= 0.20` AND `p < 0.01` triggers drift)
2. **Model Drift** (compares recent realized forecast error against validation RMSE):
   - Matches Forecast Ledger predictions whose `target_timestamp` has arrived against actual observations.
   - Triggers when `recent_rmse > 1.35 * validation_rmse` (with >= 12 matched samples).

Every check produces a structured record written to the Drift Log (`drift_log`).
"""

from __future__ import annotations

import json
import uuid
from datetime import datetime, timezone
from typing import Any, Dict, List, Tuple

import numpy as np
import pandas as pd
from scipy.stats import ks_2samp
from sklearn.metrics import root_mean_squared_error

from src.config import (
    KS_ALPHA,
    KS_STAT_THRESHOLD,
    MIN_EVAL_SAMPLES_FOR_MODEL_DRIFT,
    MODEL_DRIFT_RATIO_THRESHOLD,
    PSI_DRIFT_THRESHOLD,
    REFERENCE_STATS_JSON,
)


def compute_psi(expected_props: np.ndarray, bin_edges: np.ndarray, actual_values: np.ndarray) -> float:
    """Compute Population Stability Index (PSI) between reference bin proportions and live values."""
    eps = 1e-4
    counts, _ = np.histogram(actual_values, bins=bin_edges)
    # Include values falling outside reference min/max in outer bins
    below = np.sum(actual_values < bin_edges[0])
    above = np.sum(actual_values > bin_edges[-1])
    if len(counts) > 0:
        counts[0] += below
        counts[-1] += above

    actual_props = counts / max(counts.sum(), 1)
    e = np.clip(expected_props, eps, 1.0)
    a = np.clip(actual_props, eps, 1.0)
    return float(np.sum((a - e) * np.log(a / e)))


def run_drift_detection(
    run_id: str,
    features_df: pd.DataFrame,
    forecast_ledger_df: pd.DataFrame,
    live_window_hours: int = 168,  # Last 7 days
) -> Tuple[List[Dict[str, Any]], bool]:
    """Run Data Drift (PSI + KS) and Model Drift (RMSE ratio) checks.

    Returns `(drift_event_records, any_drift_triggered)`.
    """
    now_iso = datetime.now(timezone.utc).isoformat()
    events: List[Dict[str, Any]] = []
    any_drifted = False

    if not REFERENCE_STATS_JSON.exists():
        return events, False

    with open(REFERENCE_STATS_JSON, "r", encoding="utf-8") as f:
        ref = json.load(f)

    live_df = features_df.sort_values("timestamp").tail(live_window_hours)

    # 1. Data Drift (PSI & KS-test)
    for col, stats in ref.get("features", {}).items():
        if col not in live_df.columns:
            continue
        actual = live_df[col].dropna().values.astype(float)
        if len(actual) < 24:
            continue

        edges = np.array(stats["bin_edges"], dtype=float)
        expected = np.array(stats["expected_props"], dtype=float)
        psi = compute_psi(expected, edges, actual)
        psi_drifted = psi >= PSI_DRIFT_THRESHOLD

        if psi_drifted:
            any_drifted = True
        events.append({
            "event_id": f"{run_id}_data_psi_{col}_{uuid.uuid4().hex[:6]}",
            "run_id": run_id,
            "timestamp": now_iso,
            "metric": col,
            "drift_type": "data_drift",
            "detector": "PSI",
            "score": round(psi, 4),
            "threshold": PSI_DRIFT_THRESHOLD,
            "drifted": bool(psi_drifted),
            "action_taken": "retrain_flagged" if psi_drifted else "monitor",
            "details": f"Live mean={np.mean(actual):.2f} vs train mean={stats['mean']:.2f} (n={len(actual)}h)",
        })

        # KS-test
        ref_sample = np.array(stats.get("sample", []), dtype=float)
        if len(ref_sample) >= 50:
            ks_res = ks_2samp(ref_sample, actual)
            ks_stat = float(ks_res.statistic)
            ks_p = float(ks_res.pvalue)
            ks_drifted = (ks_stat >= KS_STAT_THRESHOLD) and (ks_p < KS_ALPHA)
            # Flag KS events clearly; only count toward severe retrain trigger alongside PSI or large shift
            if ks_drifted and ks_stat >= 0.30:
                any_drifted = True
            events.append({
                "event_id": f"{run_id}_data_ks_{col}_{uuid.uuid4().hex[:6]}",
                "run_id": run_id,
                "timestamp": now_iso,
                "metric": col,
                "drift_type": "data_drift",
                "detector": "KS_test",
                "score": round(ks_stat, 4),
                "threshold": KS_STAT_THRESHOLD,
                "drifted": bool(ks_drifted),
                "action_taken": "alert_and_monitor" if ks_drifted else "monitor",
                "details": f"p-value={ks_p:.4g} (alpha={KS_ALPHA}, n_live={len(actual)})",
            })

    # 2. Model Drift (compare realized recent forecast RMSE vs validation baseline RMSE)
    val_rmse_ref = ref.get("validation_rmse", {})
    if not forecast_ledger_df.empty and not features_df.empty:
        obs_lookup = features_df.set_index(pd.to_datetime(features_df["timestamp"], utc=True))
        ledger = forecast_ledger_df.copy()
        ledger["target_timestamp"] = pd.to_datetime(ledger["target_timestamp"], utc=True)

        for metric, ref_rmse in val_rmse_ref.items():
            if ref_rmse is None or ref_rmse <= 0 or metric not in obs_lookup.columns:
                continue
            sub = ledger.loc[ledger["metric"] == metric].sort_values("target_timestamp").tail(168)
            if sub.empty:
                continue
            matched = sub.join(obs_lookup[[metric]].rename(columns={metric: "actual"}), on="target_timestamp")
            matched = matched.dropna(subset=["forecast_value", "actual"])
            if len(matched) < MIN_EVAL_SAMPLES_FOR_MODEL_DRIFT:
                events.append({
                    "event_id": f"{run_id}_model_rmse_{metric}_{uuid.uuid4().hex[:6]}",
                    "run_id": run_id,
                    "timestamp": now_iso,
                    "metric": metric,
                    "drift_type": "model_drift",
                    "detector": "RMSE_ratio",
                    "score": 0.0,
                    "threshold": MODEL_DRIFT_RATIO_THRESHOLD,
                    "drifted": False,
                    "action_taken": "insufficient_samples",
                    "details": f"Matched realized forecasts n={len(matched)} < {MIN_EVAL_SAMPLES_FOR_MODEL_DRIFT}; waiting for target window.",
                })
                continue
            recent_rmse = float(root_mean_squared_error(matched["actual"], matched["forecast_value"]))
            ratio = recent_rmse / float(ref_rmse)
            md_drifted = ratio > MODEL_DRIFT_RATIO_THRESHOLD
            if md_drifted:
                any_drifted = True
            events.append({
                "event_id": f"{run_id}_model_rmse_{metric}_{uuid.uuid4().hex[:6]}",
                "run_id": run_id,
                "timestamp": now_iso,
                "metric": metric,
                "drift_type": "model_drift",
                "detector": "RMSE_ratio",
                "score": round(ratio, 4),
                "threshold": MODEL_DRIFT_RATIO_THRESHOLD,
                "drifted": bool(md_drifted),
                "action_taken": "retrain_triggered" if md_drifted else "monitor",
                "details": f"Recent RMSE={recent_rmse:.3f} vs Val RMSE={ref_rmse:.3f} (n={len(matched)})",
            })

    return events, any_drifted
