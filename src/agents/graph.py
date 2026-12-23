"""Single LangGraph StateGraph orchestrating all four AgentWeather agents.

Graph Topology:
    START -> forecast_agent -> alert_agent -> drift_agent -> [conditional] -> weather_report_agent -> END
                                                           \\-> END (when hourly run has no new alert)

Shared state (`AgentWeatherState`) is persisted to `data/store/agent_state.json`
and all outputs/logs are persisted to Hopsworks Feature Store + local Parquet mirror:
- Forecast Ledger (`forecast_ledger`)
- Agent Call Log (`agent_call_log`) — failed/fallback entries form the Failure Log
- Drift Log (`drift_log`)
- Alerts Log (`alerts_log`)
- Weather Reports (`weather_reports`)
"""

from __future__ import annotations

import json
import logging
import os
import subprocess
import sys
import uuid
from datetime import datetime, timezone
from typing import Any, Dict, List

import joblib
import numpy as np
import pandas as pd
import requests
from langgraph.graph import END, START, StateGraph

from src.agents.alert_rules import (
    build_fallback_alert_message,
    degrees_to_compass,
    evaluate_hazard_rules,
)
from src.agents.drift import run_drift_detection
from src.agents.llm_client import invoke_groq_with_fallback
from src.agents.state import AgentWeatherState
from src.config import (
    CITY_NAME,
    DIRECT_TARGETS,
    FORECAST_HORIZON_HOURS,
    GITHUB_REPOSITORY,
    GITHUB_TOKEN,
    METRICS_META,
    PROJECT_ROOT,
    TIMEZONE,
)
from src.storage.feature_store import FeatureStoreClient

logger = logging.getLogger("agentweather.graph")

try:
    import torch
    from src.pipelines.train import WeatherLSTM

    TORCH_AVAILABLE = True
except ImportError:
    TORCH_AVAILABLE = False


# ==========================================
# MODEL INFERENCE HELPER
# ==========================================
def _predict_single_target(model_info: Dict[str, Any], df_tail: pd.DataFrame) -> float:
    """Run inference for one target using its champion artifact from the Model Registry."""
    mname = model_info["model_name"]
    features = model_info["features"]
    artifact_path = PROJECT_ROOT / model_info["artifact_path"]
    latest_row = df_tail.iloc[[-1]]

    if mname == "naive_24h":
        val = float(latest_row[features[0]].iloc[0])
    elif mname == "sarimax":
        bundle = joblib.load(artifact_path)
        X = bundle["scaler"].transform(bundle["imputer"].transform(latest_row[bundle["exog_features"]].values))
        beta = np.array(bundle["beta"], dtype=float)
        val = float(bundle["intercept"] + (X @ beta)[0])
    elif mname == "lstm" and TORCH_AVAILABLE:
        bundle = torch.load(artifact_path, map_location="cpu", weights_only=False)
        seq_len = int(bundle["seq_len"])
        feats = bundle["features"]
        seq_df = df_tail.tail(seq_len)
        X_raw = bundle["imputer"].transform(seq_df[feats].values)
        X_sc = bundle["scaler"].transform(X_raw)
        if len(X_sc) < seq_len:
            pad = np.repeat(X_sc[:1], seq_len - len(X_sc), axis=0)
            X_sc = np.vstack([pad, X_sc])
        model = WeatherLSTM(
            input_size=bundle["input_size"],
            hidden_size=bundle["hidden_size"],
            num_layers=bundle["num_layers"],
            dropout=bundle["dropout"],
        )
        model.load_state_dict(bundle["state_dict"])
        model.eval()
        with torch.no_grad():
            inp = torch.from_numpy(X_sc.astype(np.float32)).unsqueeze(0)
            pred_s = float(model(inp).item())
        val = pred_s * float(bundle["y_std"]) + float(bundle["y_mean"])
    else:
        # Classical ML (Ridge / LightGBM / RandomForest)
        model = joblib.load(artifact_path)
        X = latest_row[features]
        if mname == "lightgbm":
            # LightGBM handles NaNs natively
            val = float(model.predict(X)[0])
        else:
            val = float(model.predict(X)[0])

    c_min = model_info.get("clip_min")
    c_max = model_info.get("clip_max")
    if c_min is not None:
        val = max(val, float(c_min))
    if c_max is not None:
        val = min(val, float(c_max))
    return val


def _maybe_dispatch_github_retrain(run_id: str, reason: str) -> bool:
    """Trigger daily_training.yml via GitHub Actions workflow_dispatch when credentials exist."""
    if not (GITHUB_TOKEN and GITHUB_REPOSITORY):
        return False
    try:
        url = f"https://api.github.com/repos/{GITHUB_REPOSITORY}/actions/workflows/daily_training.yml/dispatches"
        resp = requests.post(
            url,
            headers={
                "Authorization": f"Bearer {GITHUB_TOKEN}",
                "Accept": "application/vnd.github+json",
            },
            json={"ref": "main", "inputs": {"reason": f"drift:{run_id}:{reason[:120]}"}},
            timeout=15,
        )
        return resp.status_code in (200, 204)
    except Exception as exc:
        logger.warning("GitHub workflow dispatch failed: %s", exc)
        return False


# ==========================================
# LANGGRAPH NODES
# ==========================================
def forecast_agent_node(state: AgentWeatherState) -> Dict[str, Any]:
    """Node 1 — Forecast Agent: loads latest features & champions, produces 24h forecasts, logs to Forecast Ledger."""
    store = FeatureStoreClient(use_hopsworks=state.get("sync_hopsworks", True))
    df = store.load_features()
    registry = store.load_registry()
    if df.empty or not registry.get("models"):
        raise RuntimeError("Missing features or trained champion models in registry.")

    df_tail = df.sort_values("timestamp").tail(48).copy()
    latest = df_tail.iloc[-1]
    feat_ts = pd.to_datetime(latest["timestamp"], utc=True)
    target_ts = feat_ts + pd.Timedelta(hours=FORECAST_HORIZON_HOURS)
    issued_at = datetime.now(timezone.utc).isoformat()
    run_id = state["run_id"]

    raw_preds: Dict[str, float] = {}
    models_used: Dict[str, Dict[str, Any]] = {}
    for target in DIRECT_TARGETS:
        info = registry["models"].get(target)
        if not info:
            continue
        raw_preds[target] = _predict_single_target(info, df_tail)
        models_used[target] = {
            "model_name": info["model_name"],
            "family": info["family"],
            "version": info["version"],
        }

    # Reconstruct circular wind direction [0, 360)°
    forecasts: Dict[str, float] = {}
    for k, v in raw_preds.items():
        if not k.startswith("wind_dir_"):
            dec = METRICS_META.get(k, {}).get("decimals", 2)
            forecasts[k] = round(float(v), dec)
    if "wind_dir_sin" in raw_preds and "wind_dir_cos" in raw_preds:
        deg = float(np.rad2deg(np.arctan2(raw_preds["wind_dir_sin"], raw_preds["wind_dir_cos"])) % 360.0)
        forecasts["wind_direction_10m"] = round(deg, 0)
        models_used["wind_direction_10m"] = models_used.get("wind_dir_sin", {"model_name": "circular_ensemble", "family": "Composite", "version": 1})

    # Capture current observations for dashboard delta comparison
    current_obs: Dict[str, float] = {}
    for m in METRICS_META:
        if m in latest.index and pd.notna(latest[m]):
            current_obs[m] = round(float(latest[m]), METRICS_META[m].get("decimals", 2))

    # Write every forecast to Forecast Ledger
    ledger_records = []
    for metric, val in forecasts.items():
        m_info = models_used.get(metric, {})
        ledger_records.append({
            "run_id": run_id,
            "timestamp": feat_ts.isoformat(),
            "issued_at": issued_at,
            "target_timestamp": target_ts.isoformat(),
            "metric": metric,
            "forecast_value": float(val),
            "current_value": float(current_obs.get(metric, np.nan)),
            "model_name": m_info.get("model_name", "unknown"),
            "model_family": m_info.get("family", "unknown"),
            "model_version": int(m_info.get("version", 0)),
        })
    store.append_forecasts(ledger_records, sync_hopsworks=state.get("sync_hopsworks", True))

    trace = list(state.get("execution_trace", [])) + [f"forecast_agent: produced {len(forecasts)} forecasts for {target_ts.isoformat()}"]
    logger.info("Forecast Agent produced %d forecasts (target=%s).", len(forecasts), target_ts.isoformat())
    return {
        "feature_timestamp": feat_ts.isoformat(),
        "target_timestamp": target_ts.isoformat(),
        "current_observations": current_obs,
        "forecasts": forecasts,
        "forecast_models": models_used,
        "execution_trace": trace,
    }


def alert_agent_node(state: AgentWeatherState) -> Dict[str, Any]:
    """Node 2 — Alert Agent: fixed rules check hazards across all 6 metrics; LLM drafts audience-specific alerts."""
    store = FeatureStoreClient(use_hopsworks=state.get("sync_hopsworks", True))
    run_id = state["run_id"]
    forecasts = state.get("forecasts", {})
    triggered = evaluate_hazard_rules(forecasts)

    alerts: List[Dict[str, Any]] = []
    agent_calls = list(state.get("agent_calls", []))
    now_iso = datetime.now(timezone.utc).isoformat()

    if triggered:
        for rule in triggered:
            fallback_struct = build_fallback_alert_message(rule)

            def _fallback_json(fs=fallback_struct) -> str:
                return json.dumps(fs)

            sys_prompt = (
                "You are the AgentWeather Hazard Alert Specialist for Karachi, Pakistan. "
                "Write concise, actionable, calm public safety advisories. "
                "Respond ONLY with valid JSON containing keys: general_public, sensitive_groups, outdoor_workers."
            )
            usr_prompt = (
                f"Metric hazard triggered:\n"
                f"- Title: {rule['title']}\n"
                f"- Severity: {rule['severity'].upper()}\n"
                f"- Forecast (+24h): {rule['forecast_value']} {rule['unit']} (rule: {rule['threshold']})\n"
                f"- Full 24h context: {json.dumps(forecasts)}\n"
                "Return JSON with 1–2 practical sentences each for general_public, sensitive_groups, and outdoor_workers."
            )

            raw_resp, call_log = invoke_groq_with_fallback(
                run_id=run_id,
                agent_name=f"alert_agent:{rule['code']}",
                system_prompt=sys_prompt,
                user_prompt=usr_prompt,
                fallback_fn=_fallback_json,
                temperature=0.2,
                max_tokens=800,
            )
            agent_calls.append(call_log)

            parsed = fallback_struct
            try:
                cleaned = raw_resp.strip()
                if cleaned.startswith("```"):
                    cleaned = cleaned.split("```")[1].replace("json", "", 1).strip()
                cand = json.loads(cleaned)
                if all(k in cand for k in ("general_public", "sensitive_groups", "outdoor_workers")):
                    parsed = cand
            except Exception:
                pass

            alerts.append({
                "alert_id": f"{run_id}_{rule['code']}_{uuid.uuid4().hex[:6]}",
                "run_id": run_id,
                "timestamp": now_iso,
                "target_timestamp": state.get("target_timestamp", now_iso),
                "metric": rule["metric"],
                "code": rule["code"],
                "severity": rule["severity"],
                "title": rule["title"],
                "forecast_value": float(rule["forecast_value"]),
                "unit": rule["unit"],
                "threshold": rule["threshold"],
                "general_public": str(parsed["general_public"]),
                "sensitive_groups": str(parsed["sensitive_groups"]),
                "outdoor_workers": str(parsed["outdoor_workers"]),
                "generated_by": call_log["model_used"],
                "status": call_log["status"],
            })

        store.append_alerts(alerts, sync_hopsworks=state.get("sync_hopsworks", True))

    trace = list(state.get("execution_trace", [])) + [f"alert_agent: {len(triggered)} hazard rule(s) triggered"]
    logger.info("Alert Agent evaluated 6 metrics -> %d alert(s) triggered.", len(triggered))
    return {
        "triggered_rules": triggered,
        "alerts": alerts,
        "has_new_alert": len(alerts) > 0,
        "agent_calls": agent_calls,
        "execution_trace": trace,
    }


def drift_agent_node(state: AgentWeatherState) -> Dict[str, Any]:
    """Node 3 — Drift Agent: runs Data & Model Drift checks, logs events, flags/triggers retraining."""
    store = FeatureStoreClient(use_hopsworks=state.get("sync_hopsworks", True))
    run_id = state["run_id"]
    features_df = store.load_features()
    ledger_df = store.load_forecast_ledger()

    events, drift_detected = run_drift_detection(run_id, features_df, ledger_df)
    store.append_drift_events(events, sync_hopsworks=state.get("sync_hopsworks", True))

    retrain_triggered = False
    retrain_reason = ""
    if drift_detected:
        drifted_items = [f"{e['metric']} ({e['detector']}={e['score']})" for e in events if e["drifted"]]
        retrain_reason = "Drift exceeded threshold: " + ", ".join(drifted_items[:5])
        dispatched = _maybe_dispatch_github_retrain(run_id, retrain_reason)
        if dispatched:
            retrain_triggered = True
            logger.info("Triggered GitHub Actions retraining workflow due to drift.")
        elif state.get("trigger_retrain_subprocess", False):
            logger.info("Launching local retraining subprocess due to drift...")
            subprocess.Popen(
                [sys.executable, "-m", "src.pipelines.train", "--no-hopsworks"],
                cwd=str(PROJECT_ROOT),
            )
            retrain_triggered = True
        else:
            retrain_triggered = True  # Flagged in state & drift log for orchestrator/CI

    trace = list(state.get("execution_trace", [])) + [
        f"drift_agent: checked {len(events)} signals, drift_detected={drift_detected}, retrain_flagged={retrain_triggered}"
    ]
    logger.info("Drift Agent logged %d checks (drift_detected=%s).", len(events), drift_detected)
    return {
        "drift_events": events,
        "drift_detected": drift_detected,
        "retrain_triggered": retrain_triggered,
        "retrain_reason": retrain_reason,
        "execution_trace": trace,
    }


def _should_run_weather_report(state: AgentWeatherState) -> str:
    """Conditional edge: run Weather Report Agent daily, on new alert, or when explicitly requested."""
    if state.get("force_report") or state.get("run_mode") == "daily" or state.get("has_new_alert"):
        return "weather_report_agent"
    # Also run automatically at 00:00 UTC (05:00 PKT) during hourly runs
    try:
        hour_utc = pd.Timestamp(state.get("run_timestamp")).hour
        if hour_utc == 0:
            return "weather_report_agent"
    except Exception:
        pass
    return END


def weather_report_agent_node(state: AgentWeatherState) -> Dict[str, Any]:
    """Node 4 — Weather Report Agent: writes a broadcast news-style 24h Karachi weather & AQI report."""
    store = FeatureStoreClient(use_hopsworks=state.get("sync_hopsworks", True))
    run_id = state["run_id"]
    forecasts = state.get("forecasts", {})
    alerts = state.get("alerts", [])
    current_obs = state.get("current_observations", {})

    target_local = pd.to_datetime(state.get("target_timestamp"), utc=True).tz_convert(TIMEZONE).strftime("%A, %d %B %Y at %H:%M PKT")
    wind_dir = forecasts.get("wind_direction_10m", 240.0)
    compass = degrees_to_compass(wind_dir)

    def _fallback_report() -> str:
        temp = forecasts.get("temperature_2m", 0)
        hum = forecasts.get("relative_humidity_2m", 0)
        aqi = forecasts.get("us_aqi", 0)
        rain = forecasts.get("precipitation", 0)
        prob = forecasts.get("precipitation_probability", 0)
        uv = forecasts.get("uv_index", 0)
        wind = forecasts.get("wind_speed_10m", 0)

        aqi_desc = "Good" if aqi <= 50 else ("Moderate" if aqi <= 100 else ("Unhealthy for Sensitive Groups" if aqi <= 150 else ("Unhealthy" if aqi <= 200 else "Very Unhealthy")))
        headline = f"Karachi 24-Hour Outlook: {temp:.1f}°C, {aqi_desc} Air (AQI {aqi:.0f}), {compass} Breeze at {wind:.1f} km/h"
        alert_line = (
            f"ACTIVE ADVISORIES ({len(alerts)}): " + "; ".join(f"{a['title']} ({a['forecast_value']} {a['unit']})" for a in alerts[:3]) + "."
            if alerts
            else "No hazardous weather or air-quality alerts are triggered for this forecast window."
        )
        return (
            f"### {headline}\n\n"
            f"**KARACHI — Haal-e-Mausam Broadcast (Valid {target_local})**\n\n"
            f"Looking 24 hours ahead across {CITY_NAME}, temperatures are projected to settle near **{temp:.1f}°C** "
            f"(currently {current_obs.get('temperature_2m', temp):.1f}°C), accompanied by **{hum:.0f}% relative humidity**. "
            f"Winds are expected from the **{compass} ({wind_dir:.0f}°)** at **{wind:.1f} km/h**, sustaining the city's characteristic coastal circulation.\n\n"
            f"**Rain & Sky:** Precipitation models indicate **{rain:.2f} mm** with a **{prob:.0f}% probability of rain**. "
            f"Surface UV Index is forecast at **{uv:.2f}** — adjust sun protection accordingly during daylight hours.\n\n"
            f"**Air Quality Desk:** The EPA US Air Quality Index is forecast to reach **{aqi:.0f} ({aqi_desc})**. "
            f"{alert_line}\n\n"
            f"*Stay tuned to AgentWeather for the next hourly update.*"
        )

    sys_prompt = (
        "You are a seasoned television meteorologist anchoring the Karachi weather & air-quality desk "
        "for 'AgentWeather — Haal-e-Mausam'. Write one crisp, authoritative, news-style weather report "
        "(180–240 words) formatted in clean Markdown with a bold headline. Cover all six metrics accurately."
    )
    usr_prompt = (
        f"Valid target time: {target_local}\n"
        f"Current observations: {json.dumps(current_obs)}\n"
        f"24h-ahead forecasts: {json.dumps(forecasts)} (wind direction = {compass})\n"
        f"Triggered alerts: {json.dumps([{'title': a['title'], 'severity': a['severity'], 'value': a['forecast_value'], 'unit': a['unit']} for a in alerts])}\n"
        "Write the broadcast weather report now."
    )

    report_text, call_log = invoke_groq_with_fallback(
        run_id=run_id,
        agent_name="weather_report_agent",
        system_prompt=sys_prompt,
        user_prompt=usr_prompt,
        fallback_fn=_fallback_report,
        temperature=0.4,
        max_tokens=1400,
    )

    report_record = {
        "report_id": f"{run_id}_report",
        "run_id": run_id,
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "target_timestamp": state.get("target_timestamp", ""),
        "report_markdown": report_text,
        "alert_count": int(len(alerts)),
        "generated_by": call_log["model_used"],
        "status": call_log["status"],
    }
    store.append_weather_report(report_record, sync_hopsworks=state.get("sync_hopsworks", True))

    agent_calls = list(state.get("agent_calls", [])) + [call_log]
    trace = list(state.get("execution_trace", [])) + [f"weather_report_agent: generated report ({call_log['status']})"]
    logger.info("Weather Report Agent completed (model=%s, status=%s).", call_log["model_used"], call_log["status"])
    return {
        "weather_report_executed": True,
        "weather_report": report_record,
        "agent_calls": agent_calls,
        "execution_trace": trace,
    }


def build_agentweather_graph():
    """Compile and return the single AgentWeather LangGraph StateGraph."""
    builder = StateGraph(AgentWeatherState)
    builder.add_node("forecast_agent", forecast_agent_node)
    builder.add_node("alert_agent", alert_agent_node)
    builder.add_node("drift_agent", drift_agent_node)
    builder.add_node("weather_report_agent", weather_report_agent_node)

    builder.add_edge(START, "forecast_agent")
    builder.add_edge("forecast_agent", "alert_agent")
    builder.add_edge("alert_agent", "drift_agent")
    builder.add_conditional_edges(
        "drift_agent",
        _should_run_weather_report,
        {"weather_report_agent": "weather_report_agent", END: END},
    )
    builder.add_edge("weather_report_agent", END)
    return builder.compile()


def execute_agent_cycle(
    run_mode: str = "hourly",
    force_report: bool = False,
    sync_hopsworks: bool = True,
    trigger_retrain_subprocess: bool = False,
) -> AgentWeatherState:
    """Execute one full LangGraph cycle and persist agent calls & shared state."""
    run_id = f"run_{datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%S')}_{uuid.uuid4().hex[:5]}"
    initial_state: AgentWeatherState = {
        "run_id": run_id,
        "run_mode": run_mode,
        "run_timestamp": datetime.now(timezone.utc).isoformat(),
        "force_report": force_report,
        "sync_hopsworks": sync_hopsworks,
        "trigger_retrain_subprocess": trigger_retrain_subprocess,
        "agent_calls": [],
        "execution_trace": [],
        "errors": [],
        "weather_report_executed": False,
    }

    graph = build_agentweather_graph()
    final_state = graph.invoke(initial_state)

    store = FeatureStoreClient(use_hopsworks=sync_hopsworks)
    if final_state.get("agent_calls"):
        store.append_agent_calls(final_state["agent_calls"], sync_hopsworks=sync_hopsworks)
    store.save_agent_state(dict(final_state))
    return final_state
