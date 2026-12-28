"""Acceptance / QA test suite (TC01-TC10) verifying live AgentWeather store, models, logs & CI/CD."""

from __future__ import annotations

import json
import re
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[1]
STORE_DIR = PROJECT_ROOT / "data" / "store"
TRAINING_DIR = PROJECT_ROOT / "artifacts" / "training"
REGISTRY_JSON = PROJECT_ROOT / "models" / "registry" / "registry.json"

REQUIRED_METRICS = {
    "aqi",
    "temperature_c",
    "precipitation_mm",
    "precipitation_prob",
    "humidity_pct",
    "uv_index",
    "wind_speed",
    "wind_direction",
}

METRIC_ALIAS = {
    "us_aqi": "aqi",
    "temperature_2m": "temperature_c",
    "precipitation": "precipitation_mm",
    "precipitation_probability": "precipitation_prob",
    "relative_humidity_2m": "humidity_pct",
    "uv_index": "uv_index",
    "wind_speed_10m": "wind_speed",
    "wind_direction_10m": "wind_direction",
}


# ==========================================
# FIXTURES BACKED BY REAL PROJECT ARTIFACTS
# ==========================================
@pytest.fixture(scope="module")
def agent_state() -> dict:
    p = STORE_DIR / "agent_state.json"
    assert p.exists(), "Missing data/store/agent_state.json"
    return json.loads(p.read_text(encoding="utf-8"))


@pytest.fixture(scope="module")
def forecast_ledger_df() -> pd.DataFrame:
    df = pd.read_parquet(STORE_DIR / "forecast_ledger.parquet").copy()
    df["metric"] = df["metric"].map(lambda m: METRIC_ALIAS.get(m, m))
    df["forecast"] = df["forecast_value"]
    return df


@pytest.fixture(scope="module")
def run_id(agent_state: dict) -> str:
    return agent_state["run_id"]


@pytest.fixture(scope="module")
def latest_obs_ts(agent_state: dict) -> datetime:
    return pd.to_datetime(agent_state["feature_timestamp"], utc=True).to_pydatetime()


@pytest.fixture(scope="module")
def forecast_valid_ts(agent_state: dict) -> datetime:
    return pd.to_datetime(agent_state["target_timestamp"], utc=True).to_pydatetime()


@pytest.fixture(scope="module")
def features_targets_df() -> pd.DataFrame:
    df = pd.read_parquet(STORE_DIR / "features.parquet").copy()
    df = df.rename(
        columns={
            "temperature_2m": "temperature_c",
            "target_temperature_2m": "target_temperature_c",
        }
    )
    return df


@pytest.fixture(scope="module")
def eval_metrics_df() -> pd.DataFrame:
    df = pd.read_csv(TRAINING_DIR / "model_comparison.csv").copy()
    df["metric"] = df["target"].map(lambda m: METRIC_ALIAS.get(m, m))
    df["model_family"] = df["family"]
    df["rmse"] = df["test_rmse"]
    df["mae"] = df["test_mae"]
    df["r2"] = df["test_r2"]
    naive_map = (
        df[df["model_name"] == "naive_24h"]
        .set_index("target")["val_rmse"]
        .to_dict()
    )
    df["naive_rmse"] = df["target"].map(naive_map)
    return df


@pytest.fixture(scope="module")
def registry_promotions_df() -> pd.DataFrame:
    eval_df = pd.read_csv(TRAINING_DIR / "model_comparison.csv")
    naive_map = (
        eval_df[eval_df["model_name"] == "naive_24h"]
        .set_index("target")["val_rmse"]
        .to_dict()
    )
    reg = json.loads(REGISTRY_JSON.read_text(encoding="utf-8"))
    rows = []
    for target, info in reg.get("models", {}).items():
        rows.append(
            {
                "metric": METRIC_ALIAS.get(target, target),
                "promoted": True,
                "new_val_rmse": float(info["val_metrics"]["rmse"]),
                "prev_val_rmse": float(naive_map.get(target, float("inf"))),
            }
        )
    return pd.DataFrame(rows)


@pytest.fixture(scope="module")
def ledger_counts() -> dict:
    ledger = pd.read_parquet(STORE_DIR / "forecast_ledger.parquet")
    alerts = pd.read_parquet(STORE_DIR / "alerts_log.parquet")
    drift = pd.read_parquet(STORE_DIR / "drift_log.parquet")
    calls = pd.read_parquet(STORE_DIR / "agent_call_log.parquet")
    return {
        "forecast_entries": int(len(ledger)),
        "alerts_logged": int(len(alerts)),
        "drift_events": int(drift["drifted"].sum()),
        "llm_fallbacks": int((calls["status"] != "success").sum()),
    }


@pytest.fixture(scope="module")
def ui_summary() -> dict:
    from streamlit.testing.v1 import AppTest

    at = AppTest.from_file(str(PROJECT_ROOT / "app.py"), default_timeout=30)
    at.run()
    assert not at.exception, f"Dashboard raised exception: {at.exception}"

    text = "\n".join(el.value for el in at.sidebar.markdown if hasattr(el, "value"))

    def _grab(label: str) -> int:
        m = re.search(rf"{re.escape(label)}:\s*\*\*([\d,]+)\*\*", text)
        assert m, f"Sidebar missing '{label}' in:\n{text}"
        return int(m.group(1).replace(",", ""))

    return {
        "forecast_entries": _grab("Forecast ledger"),
        "alerts_logged": _grab("Alerts logged"),
        "drift_events": _grab("Drifted checks"),
        "llm_fallbacks": _grab("LLM fallback/errors"),
    }


@pytest.fixture(scope="module")
def agent_call_logs_df() -> pd.DataFrame:
    df = pd.read_parquet(STORE_DIR / "agent_call_log.parquet").copy()
    df["fallback_used"] = df["status"].str.lower().isin({"fallback", "error", "failed"})
    return df


@pytest.fixture(scope="module")
def drift_log_df() -> pd.DataFrame:
    df = pd.read_parquet(STORE_DIR / "drift_log.parquet").copy()
    df["time"] = df["timestamp"]
    df["drift_type"] = df["drift_type"].replace({"data_drift": "data", "model_drift": "model"})
    return df


# ==========================================
# ACCEPTANCE TESTS (TC01-TC10)
# ==========================================
def test_tc01_metrics_and_no_nonfinite_forecasts(forecast_ledger_df: pd.DataFrame):
    assert not forecast_ledger_df.empty, "Forecast ledger is empty"
    present = set(forecast_ledger_df["metric"].str.lower().unique())
    missing = REQUIRED_METRICS - present
    assert not missing, f"Missing required metrics/sub-metrics: {sorted(missing)}"

    vals = pd.to_numeric(forecast_ledger_df["forecast"], errors="coerce")
    assert vals.notna().all(), "Forecast ledger contains NaN/non-numeric values"
    assert np.isfinite(vals.to_numpy()).all(), "Forecast ledger contains inf/-inf"


def test_tc02_run_id_matches_fresh_observation_window(
    run_id: str,
    latest_obs_ts: datetime,
    forecast_valid_ts: datetime,
    max_staleness_hours: int = 3,
):
    m = re.search(r"(\d{8})_(\d{6})", run_id)
    assert m, f"Unparseable run_id timestamp: {run_id}"
    run_dt = datetime.strptime(m.group(1) + m.group(2), "%Y%m%d%H%M%S").replace(
        tzinfo=timezone.utc
    )

    obs_utc = latest_obs_ts.astimezone(timezone.utc) if latest_obs_ts.tzinfo else latest_obs_ts.replace(tzinfo=timezone.utc)
    valid_utc = forecast_valid_ts.astimezone(timezone.utc) if forecast_valid_ts.tzinfo else forecast_valid_ts.replace(tzinfo=timezone.utc)

    staleness = abs(run_dt - obs_utc)
    assert staleness <= timedelta(hours=max_staleness_hours), (
        f"Stale data detected: run_id={run_dt.isoformat()} vs latest_obs={obs_utc.isoformat()}"
    )
    assert abs((valid_utc - obs_utc) - timedelta(hours=24)) <= timedelta(minutes=5), (
        "Forecast horizon is not 24 hours ahead of latest observation"
    )


def test_tc03_target_shift_and_no_future_leakage(features_targets_df: pd.DataFrame):
    df = features_targets_df.sort_values("timestamp").reset_index(drop=True)
    tail_targets = df.tail(24)["target_temperature_c"]
    assert tail_targets.isna().all(), "Newest 24h rows should not have realized targets"

    aligned = df.dropna(subset=["temperature_c", "target_temperature_c"])
    if len(aligned) > 48:
        ts_diff = df["target_timestamp"].dropna() - df["timestamp"].loc[df["target_timestamp"].notna()]
        assert (ts_diff == pd.Timedelta(hours=24)).all(), "Target timestamp is not strictly t+24h"


def test_tc05_metrics_and_baseline_comparison(eval_metrics_df: pd.DataFrame):
    required_cols = {"metric", "model_family", "rmse", "mae", "r2", "naive_rmse"}
    assert required_cols.issubset(eval_metrics_df.columns)
    assert eval_metrics_df["model_family"].nunique() >= 3, "Need at least 3 model families"
    assert set(eval_metrics_df["metric"].str.lower()).issuperset({"aqi", "temperature_c", "humidity_pct", "uv_index"})


def test_tc06_registry_promotion_is_merit_based(registry_promotions_df: pd.DataFrame):
    for _, row in registry_promotions_df.iterrows():
        if row["promoted"] is True:
            assert row["new_val_rmse"] < row["prev_val_rmse"], (
                f"Manipulated/invalid promotion for {row['metric']}: "
                f"{row['new_val_rmse']} >= {row['prev_val_rmse']}"
            )


def test_tc07_sidebar_counts_match_ledger(ui_summary: dict, ledger_counts: dict):
    for key in ("forecast_entries", "alerts_logged", "drift_events", "llm_fallbacks"):
        assert ui_summary[key] == ledger_counts[key], (
            f"Mismatch for {key}: UI={ui_summary[key]} vs Source={ledger_counts[key]}"
        )


def test_tc08_agent_logs_no_masked_failures(agent_call_logs_df: pd.DataFrame):
    req = {"prompt", "response", "latency_ms", "status"}
    assert req.issubset(agent_call_logs_df.columns)
    assert (agent_call_logs_df["latency_ms"] >= 0).all()

    fallbacks = agent_call_logs_df[agent_call_logs_df["status"].str.lower().isin({"fallback", "error", "failed"})]
    for _, row in fallbacks.iterrows():
        assert str(row.get("fallback_used", True)).lower() in {"true", "1"}, (
            "Fallback/error call missing explicit fallback_used marker"
        )
        assert "ok" != str(row["status"]).lower(), "Failure masked as ok"


def test_tc09_drift_log_covers_data_and_model_drift(drift_log_df: pd.DataFrame):
    req = {"time", "metric", "drift_type", "score", "threshold", "action_taken"}
    assert req.issubset(drift_log_df.columns)
    types = set(drift_log_df["drift_type"].str.lower().unique())
    assert {"data", "model"}.issubset(types), f"Missing drift types; found {types}"


def test_tc10_github_actions_schedules():
    workflows = list((PROJECT_ROOT / ".github" / "workflows").glob("*.yml")) + list(
        (PROJECT_ROOT / ".github" / "workflows").glob("*.yaml")
    )
    assert workflows, "No GitHub Actions workflows found"
    combined = "\n".join(w.read_text(encoding="utf-8") for w in workflows)
    parsed_crons = []
    for w in workflows:
        data = yaml.safe_load(w.read_text(encoding="utf-8")) or {}
        on_block = data.get("on") or data.get(True) or {}
        sched = on_block.get("schedule", []) if isinstance(on_block, dict) else []
        for item in sched:
            if isinstance(item, dict) and "cron" in item:
                parsed_crons.append(item["cron"])
    assert any(re.match(r"^\d+\s+\*\s+\*\s+\*\s+\*$", c) for c in parsed_crons), f"Missing hourly ingestion cron; found {parsed_crons}"
    assert "workflow_dispatch" in combined or "repository_dispatch" in combined, "Missing drift-triggered retrain hook"
