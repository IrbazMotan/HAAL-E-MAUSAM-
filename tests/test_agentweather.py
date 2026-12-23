"""Unit & integration tests for AgentWeather core pipelines and agentic layer."""

from __future__ import annotations

import json
import numpy as np
import pandas as pd

from src.agents.alert_rules import (
    build_fallback_alert_message,
    degrees_to_compass,
    evaluate_hazard_rules,
)
from src.agents.drift import compute_psi, run_drift_detection
from src.agents.graph import build_agentweather_graph
from src.agents.llm_client import invoke_groq_with_fallback
from src.features.build_lag_features import build_features_and_targets, get_model_feature_columns
from src.features.pipeline_utils import (
    fuse_weather_and_forecast_sources,
    impute_missing_values,
    validate_physical_ranges,
)


def _sample_hourly_raw(n: int = 96) -> pd.DataFrame:
    ts = pd.date_range("2026-06-01 00:00", periods=n, freq="h", tz="Asia/Karachi")
    rng = np.random.default_rng(42)
    return pd.DataFrame({
        "timestamp": ts.strftime("%Y-%m-%d %H:%M:%S"),
        "temperature_2m": 30 + 3 * np.sin(np.arange(n) * 2 * np.pi / 24) + rng.normal(0, 0.3, n),
        "relative_humidity_2m": np.clip(65 + 10 * np.cos(np.arange(n) * 2 * np.pi / 24), 0, 100),
        "dew_point_2m": 22 + rng.normal(0, 0.2, n),
        "apparent_temperature": 33 + rng.normal(0, 0.4, n),
        "precipitation": np.where(np.arange(n) % 24 == 0, 1.5, 0.0),
        "rain": np.where(np.arange(n) % 24 == 0, 1.5, 0.0),
        "pressure_msl": 1005 + rng.normal(0, 0.5, n),
        "surface_pressure": 1004 + rng.normal(0, 0.5, n),
        "cloud_cover": np.clip(20 + rng.normal(0, 5, n), 0, 100),
        "wind_speed_10m": np.clip(18 + rng.normal(0, 2, n), 0, 80),
        "wind_direction_10m": (235 + rng.normal(0, 10, n)) % 360,
        "wind_gusts_10m": np.clip(26 + rng.normal(0, 3, n), 0, 100),
        "shortwave_radiation": np.clip(400 * np.sin(np.arange(n) * 2 * np.pi / 24), 0, 1000),
        "is_day": ((ts.hour >= 6) & (ts.hour < 18)).astype(int),
    })


def test_validate_physical_ranges_flags_invalid():
    df = _sample_hourly_raw(12)
    df.loc[0, "temperature_2m"] = 999.0  # Impossible
    df.loc[1, "us_aqi"] = -15.0  # Impossible
    df.loc[2, "us_aqi"] = 120.0
    cleaned, counts = validate_physical_ranges(df)
    assert np.isnan(cleaned.loc[0, "temperature_2m"])
    assert np.isnan(cleaned.loc[1, "us_aqi"])
    assert cleaned.loc[2, "us_aqi"] == 120.0
    assert counts["temperature_2m"] == 1
    assert counts["us_aqi"] == 1


def test_fuse_and_impute_pipeline():
    weather = _sample_hourly_raw(48)
    forecast = weather[["timestamp", "temperature_2m", "relative_humidity_2m", "precipitation", "wind_speed_10m", "wind_direction_10m"]].copy()
    forecast["uv_index"] = 5.0
    forecast["precipitation_probability"] = 20.0
    aqi = weather[["timestamp"]].copy()
    aqi["us_aqi"] = 110.0
    aqi["european_aqi"] = 55.0
    aqi["pm2_5"] = 40.0
    aqi["pm10"] = 85.0
    # Inject a short gap to verify imputation
    aqi.loc[5:6, "us_aqi"] = np.nan

    fused = fuse_weather_and_forecast_sources(weather, forecast, aqi)
    assert len(fused) == 48
    assert "uv_index" in fused.columns
    assert "temp_source_diff" in fused.columns

    imputed, imputed_counts = impute_missing_values(fused)
    assert imputed["us_aqi"].isna().sum() == 0
    assert imputed_counts["us_aqi"] == 2
    assert imputed["us_aqi_was_missing"].sum() == 2


def test_build_features_and_24h_target_shift():
    weather = _sample_hourly_raw(96)
    weather["uv_index"] = 4.0
    weather["precipitation_probability"] = 15.0
    weather["us_aqi"] = np.arange(96, dtype=float) + 50.0
    weather["pm2_5"] = 30.0
    weather["pm10"] = 60.0
    weather["timestamp"] = pd.to_datetime(weather["timestamp"]).dt.tz_localize("Asia/Karachi").dt.tz_convert("UTC")

    feat_df = build_features_and_targets(weather, include_targets=True, horizon=24)
    # Row 0 target must equal row 24 observation
    assert feat_df.loc[0, "target_us_aqi"] == feat_df.loc[24, "us_aqi"]
    # Newest 24 rows must have NaN targets (forecast-only)
    assert feat_df["target_us_aqi"].tail(24).isna().all()
    model_cols = get_model_feature_columns(feat_df)
    assert not any(c.startswith("target_") for c in model_cols)
    assert "hour_sin" in model_cols and "wind_dir_sin" in model_cols


def test_hazard_rules_cover_all_six_metrics():
    extreme_forecast = {
        "us_aqi": 220.0,
        "temperature_2m": 41.0,
        "precipitation": 16.0,
        "precipitation_probability": 90.0,
        "relative_humidity_2m": 92.0,
        "uv_index": 11.5,
        "wind_speed_10m": 48.0,
        "wind_direction_10m": 225.0,
    }
    triggered = evaluate_hazard_rules(extreme_forecast)
    metrics_hit = {r["metric"] for r in triggered}
    assert {"us_aqi", "temperature_2m", "precipitation", "relative_humidity_2m", "uv_index", "wind_speed_10m"}.issubset(metrics_hit)
    for r in triggered:
        msg = build_fallback_alert_message(r)
        assert all(k in msg and len(msg[k]) > 20 for k in ("general_public", "sensitive_groups", "outdoor_workers"))

    assert degrees_to_compass(0) == "N"
    assert degrees_to_compass(225) == "SW"


def test_psi_detects_shift():
    rng = np.random.default_rng(7)
    ref = rng.normal(30, 3, 2000)
    quantiles = np.unique(np.quantile(ref, np.linspace(0, 1, 11)))
    counts, edges = np.histogram(ref, bins=quantiles)
    expected = counts / counts.sum()

    same = rng.normal(30, 3, 500)
    shifted = rng.normal(40, 3, 500)
    assert compute_psi(expected, edges, same) < 0.10
    assert compute_psi(expected, edges, shifted) > 0.25


def test_run_drift_detection_model_drift(tmp_path, monkeypatch):
    ref_file = tmp_path / "ref.json"
    ref_stats = {
        "features": {
            "temperature_2m": {
                "mean": 30.0,
                "std": 3.0,
                "bin_edges": [20.0, 25.0, 30.0, 35.0, 40.0],
                "expected_props": [0.1, 0.4, 0.4, 0.1],
                "sample": list(np.linspace(24, 36, 100)),
            }
        },
        "validation_rmse": {"temperature_2m": 1.0},
    }
    ref_file.write_text(json.dumps(ref_stats), encoding="utf-8")
    monkeypatch.setattr("src.agents.drift.REFERENCE_STATS_JSON", ref_file)

    ts = pd.date_range("2026-07-01", periods=48, freq="h", tz="UTC")
    features_df = pd.DataFrame({"timestamp": ts, "temperature_2m": 30.0})
    ledger_df = pd.DataFrame({
        "target_timestamp": ts[:20],
        "metric": "temperature_2m",
        "forecast_value": 35.0,  # Error = 5.0 vs val RMSE = 1.0 -> ratio = 5.0x
    })

    events, drifted = run_drift_detection("test_run", features_df, ledger_df)
    assert drifted is True
    md = [e for e in events if e["drift_type"] == "model_drift"]
    assert len(md) == 1 and md[0]["drifted"] is True and md[0]["score"] == 5.0


def test_llm_fallback_logging_without_key(monkeypatch):
    monkeypatch.setattr("src.agents.llm_client.GROQ_API_KEY", "")
    text, log = invoke_groq_with_fallback(
        run_id="r1",
        agent_name="test_agent",
        system_prompt="sys",
        user_prompt="usr",
        fallback_fn=lambda: "fallback output",
    )
    assert text == "fallback output"
    assert log["status"] == "fallback"
    assert log["model_used"] == "deterministic_fallback"
    assert log["latency_ms"] >= 0


def test_langgraph_compiles():
    graph = build_agentweather_graph()
    node_names = set(graph.nodes.keys())
    assert {"forecast_agent", "alert_agent", "drift_agent", "weather_report_agent"}.issubset(node_names)
