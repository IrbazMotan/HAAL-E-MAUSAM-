"""Shared LangGraph state definition persisted between AgentWeather runs."""

from __future__ import annotations

from typing import Any, Dict, List, TypedDict


class AgentWeatherState(TypedDict, total=False):
    run_id: str
    run_mode: str  # "hourly" | "daily" | "manual"
    run_timestamp: str
    force_report: bool
    sync_hopsworks: bool
    trigger_retrain_subprocess: bool

    # Forecast Agent outputs
    feature_timestamp: str
    target_timestamp: str
    current_observations: Dict[str, float]
    forecasts: Dict[str, float]
    forecast_models: Dict[str, Dict[str, Any]]

    # Alert Agent outputs
    triggered_rules: List[Dict[str, Any]]
    alerts: List[Dict[str, Any]]
    has_new_alert: bool

    # Drift Agent outputs
    drift_events: List[Dict[str, Any]]
    drift_detected: bool
    retrain_triggered: bool
    retrain_reason: str

    # Weather Report Agent outputs
    weather_report_executed: bool
    weather_report: Dict[str, Any]

    # Observability / tracing
    agent_calls: List[Dict[str, Any]]
    execution_trace: List[str]
    errors: List[str]
