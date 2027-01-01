"""AgentWeather (Haal-e-Mausam) — Karachi 24-Hour Weather & AQI Broadcast Dashboard.

Presents:
1. 24h forecasts for all six metrics (AQI, Temperature, Precipitation/Rain Prob, Humidity, UV Index, Wind)
2. The news-style broadcast weather report
3. "Agent Activity" panel: audience-segmented hazard alerts & LangGraph execution trace
4. Model Registry leaderboard, EDA visualizations & SHAP explainability
5. Drift events/metrics (Data Drift PSI/KS + Model Drift RMSE ratio) & LLM Call / Failure Logs
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from src.agents.alert_rules import degrees_to_compass
from src.config import (
    CITY_NAME,
    COUNTRY,
    DISPLAY_TARGETS,
    EDA_DIR,
    METRICS_META,
    REFERENCE_STATS_JSON,
    SHAP_DIR,
    TIMEZONE,
    TRAINING_DIR,
)
from src.storage.feature_store import FeatureStoreClient

st.set_page_config(
    page_title="AgentWeather | Karachi 24h Forecast",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ==========================================
# EDITORIAL / PROFESSIONAL DESIGN SYSTEM
# ==========================================
st.markdown(
    """
    <style>
      /* Global canvas & typography */
      .stApp {
        background-color: #F8FAFC;
        color: #0F172A;
      }
      section[data-testid="stSidebar"] {
        background-color: #FFFFFF;
        border-right: 1px solid #E2E8F0;
      }
      .block-container {
        padding-top: 1.5rem;
        padding-bottom: 2.5rem;
        max-width: 1280px;
      }

      /* Sidebar brand & section headers */
      .sb-brand {
        font-size: 1.25rem;
        font-weight: 800;
        color: #0F172A;
        letter-spacing: -0.025em;
        margin-bottom: 0.1rem;
      }
      .sb-sub {
        font-size: 0.78rem;
        color: #64748B;
        text-transform: uppercase;
        letter-spacing: 0.08em;
        font-weight: 600;
        margin-bottom: 0.5rem;
      }
      .sb-section {
        font-size: 0.70rem;
        font-weight: 700;
        color: #94A3B8;
        text-transform: uppercase;
        letter-spacing: 0.09em;
        margin-top: 0.25rem;
        margin-bottom: 0.45rem;
      }
      .sb-status-row {
        font-size: 0.85rem;
        color: #334155;
        padding: 0.28rem 0;
        border-bottom: 1px solid #F1F5F9;
      }

      /* Hero banner */
      .hero-banner {
        background: linear-gradient(135deg, #0F172A 0%, #1E293B 58%, #0E4F6B 100%);
        color: #FFFFFF;
        padding: 1.55rem 1.9rem;
        border-radius: 14px;
        margin-bottom: 1.35rem;
        border: 1px solid #1E293B;
        box-shadow: 0 10px 28px rgba(15, 23, 42, 0.12);
      }
      .hero-eyebrow {
        display: inline-flex;
        align-items: center;
        gap: 0.45rem;
        font-size: 0.72rem;
        font-weight: 700;
        text-transform: uppercase;
        letter-spacing: 0.1em;
        color: #94A3B8;
        margin-bottom: 0.45rem;
      }
      .live-dot {
        width: 7px;
        height: 7px;
        border-radius: 50%;
        background-color: #10B981;
        display: inline-block;
        box-shadow: 0 0 0 3px rgba(16, 185, 129, 0.22);
      }
      .hero-title {
        font-size: 1.85rem;
        font-weight: 750;
        margin: 0;
        letter-spacing: -0.025em;
        line-height: 1.2;
        color: #F8FAFC;
      }
      .hero-desc {
        font-size: 0.90rem;
        color: #CBD5E1;
        margin-top: 0.3rem;
        font-weight: 400;
      }
      .hero-meta-row {
        display: flex;
        flex-wrap: wrap;
        gap: 0.6rem;
        margin-top: 1.05rem;
      }
      .hero-pill {
        background: rgba(255, 255, 255, 0.08);
        border: 1px solid rgba(255, 255, 255, 0.14);
        border-radius: 8px;
        padding: 0.34rem 0.72rem;
        font-size: 0.78rem;
        color: #E2E8F0;
        font-variant-numeric: tabular-nums;
      }
      .hero-pill b {
        color: #FFFFFF;
        font-weight: 600;
        margin-right: 0.25rem;
      }

      /* Section header */
      .section-kicker {
        font-size: 0.72rem;
        font-weight: 700;
        text-transform: uppercase;
        letter-spacing: 0.09em;
        color: #64748B;
        margin-bottom: 0.15rem;
      }
      .section-title {
        font-size: 1.25rem;
        font-weight: 700;
        color: #0F172A;
        letter-spacing: -0.015em;
        margin-bottom: 0.85rem;
      }

      /* KPI cards */
      .kpi-card {
        background: #FFFFFF;
        border: 1px solid #E2E8F0;
        border-top: 3px solid #0E4F6B;
        border-radius: 10px;
        padding: 1.05rem 1.25rem;
        box-shadow: 0 1px 3px rgba(15, 23, 42, 0.04);
        margin-bottom: 0.9rem;
        transition: border-color 0.15s ease, box-shadow 0.15s ease;
      }
      .kpi-card:hover {
        border-color: #CBD5E1;
        border-top-color: #0284C7;
        box-shadow: 0 6px 18px rgba(15, 23, 42, 0.06);
      }
      .kpi-top {
        display: flex;
        justify-content: space-between;
        align-items: center;
        gap: 0.5rem;
      }
      .kpi-label {
        font-size: 0.72rem;
        text-transform: uppercase;
        letter-spacing: 0.08em;
        color: #64748B;
        font-weight: 700;
        white-space: nowrap;
      }
      .badge-model {
        display: inline-block;
        background: #F1F5F9;
        border: 1px solid #E2E8F0;
        color: #334155;
        font-size: 0.66rem;
        font-weight: 700;
        text-transform: uppercase;
        letter-spacing: 0.04em;
        padding: 0.12rem 0.48rem;
        border-radius: 6px;
        white-space: nowrap;
      }
      .kpi-value {
        font-size: 1.80rem;
        font-weight: 750;
        color: #0F172A;
        margin: 0.35rem 0 0.25rem 0;
        line-height: 1.15;
        white-space: nowrap;
        font-variant-numeric: tabular-nums;
        letter-spacing: -0.02em;
      }
      .kpi-meta {
        font-size: 0.80rem;
        color: #64748B;
        font-variant-numeric: tabular-nums;
      }

      /* Tabs bar polish */
      button[data-baseweb="tab"] {
        font-size: 0.88rem !important;
        font-weight: 600 !important;
        color: #64748B !important;
        padding: 0.55rem 0.25rem !important;
        margin-right: 1.1rem !important;
      }
      button[data-baseweb="tab"][aria-selected="true"] {
        color: #0F172A !important;
        border-bottom-color: #0E4F6B !important;
      }

      /* Report editorial container */
      .report-box {
        background: #FFFFFF;
        border: 1px solid #E2E8F0;
        border-left: 4px solid #0E4F6B;
        border-radius: 10px;
        padding: 1.35rem 1.65rem;
        box-shadow: 0 2px 10px rgba(15, 23, 42, 0.03);
        color: #1E293B;
        line-height: 1.62;
        font-size: 0.94rem;
      }

      /* Alert cards */
      .alert-critical { border: 1px solid #FECACA; border-left: 4px solid #B91C1C; background: #FEF2F2; padding: 0.95rem 1.15rem; border-radius: 8px; margin-bottom: 0.75rem; }
      .alert-warning  { border: 1px solid #FDE68A; border-left: 4px solid #B45309; background: #FFFBEB; padding: 0.95rem 1.15rem; border-radius: 8px; margin-bottom: 0.75rem; }
      .alert-watch    { border: 1px solid #BAE6FD; border-left: 4px solid #0369A1; background: #F0F9FF; padding: 0.95rem 1.15rem; border-radius: 8px; margin-bottom: 0.75rem; }
      .sev-pill { font-size: 0.66rem; font-weight: 700; text-transform: uppercase; letter-spacing: 0.06em; padding: 0.14rem 0.5rem; border-radius: 4px; color: #FFFFFF; }
      .sev-critical { background: #B91C1C; }
      .sev-warning  { background: #B45309; }
      .sev-watch    { background: #0369A1; }

      /* Trace cards */
      .trace-item {
        background: #FFFFFF;
        border: 1px solid #E2E8F0;
        border-left: 3px solid #0E4F6B;
        border-radius: 8px;
        padding: 0.6rem 0.85rem;
        margin-bottom: 0.45rem;
        font-size: 0.83rem;
        color: #334155;
      }
      .trace-step {
        font-size: 0.68rem;
        font-weight: 700;
        text-transform: uppercase;
        letter-spacing: 0.06em;
        color: #0E4F6B;
        display: block;
        margin-bottom: 0.12rem;
      }
    </style>
    """,
    unsafe_allow_html=True,
)


# ==========================================
# DATA LOADERS
# ==========================================
@st.cache_data(ttl=60, show_spinner=False)
def load_all_state() -> Dict[str, Any]:
    store = FeatureStoreClient(use_hopsworks=False)
    features_df = store.load_features()
    ledger_df = store.load_forecast_ledger()
    calls_df = store.load_agent_call_log()
    drift_df = store.load_drift_log()
    alerts_df = store.load_alerts_log()
    reports_df = store.load_weather_reports()
    agent_state = store.load_agent_state()
    registry = store.load_registry()

    def _read_json(path: Path) -> Dict[str, Any]:
        if path.exists():
            with open(path, "r", encoding="utf-8") as f:
                return json.load(f)
        return {}

    eval_csv = TRAINING_DIR / "model_comparison.csv"
    eval_df = pd.read_csv(eval_csv) if eval_csv.exists() else pd.DataFrame()

    return {
        "features": features_df,
        "ledger": ledger_df,
        "calls": calls_df,
        "drift": drift_df,
        "alerts": alerts_df,
        "reports": reports_df,
        "state": agent_state,
        "registry": registry,
        "eda": _read_json(EDA_DIR / "eda_summary.json"),
        "shap": _read_json(SHAP_DIR / "shap_summary.json"),
        "training": _read_json(TRAINING_DIR / "training_summary.json"),
        "ref_stats": _read_json(REFERENCE_STATS_JSON),
        "eval_df": eval_df,
    }


def _fmt_local(ts_str: str | None) -> str:
    if not ts_str:
        return "—"
    try:
        return pd.to_datetime(ts_str, utc=True).tz_convert(TIMEZONE).strftime("%a, %d %b %Y · %H:%M PKT")
    except Exception:
        return str(ts_str)


def _aqi_category(aqi: float) -> str:
    if aqi <= 50:
        return "Good"
    if aqi <= 100:
        return "Moderate"
    if aqi <= 150:
        return "Sensitive"
    if aqi <= 200:
        return "Unhealthy"
    if aqi <= 300:
        return "Very Unhealthy"
    return "Hazardous"


def _build_trend_figure(features_df: pd.DataFrame, metric: str, forecast_val: float | None, target_ts_str: str | None, lookback_hours: int = 120) -> go.Figure:
    sub = features_df.sort_values("timestamp").tail(lookback_hours).copy()
    sub["local_ts"] = pd.to_datetime(sub["timestamp"], utc=True).dt.tz_convert(TIMEZONE)
    meta = METRICS_META[metric]

    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=sub["local_ts"],
            y=sub[metric],
            mode="lines",
            name="Observed",
            line=dict(color="#0F172A", width=2.0),
            fill="tozeroy",
            fillcolor="rgba(15, 23, 42, 0.05)",
        )
    )
    if forecast_val is not None and target_ts_str:
        last_ts = sub["local_ts"].iloc[-1]
        last_val = sub[metric].iloc[-1]
        tgt_ts = pd.to_datetime(target_ts_str, utc=True).tz_convert(TIMEZONE)
        fig.add_trace(
            go.Scatter(
                x=[last_ts, tgt_ts],
                y=[last_val, forecast_val],
                mode="lines+markers",
                name="+24h Forecast",
                line=dict(color="#0284C7", width=2.2, dash="dash"),
                marker=dict(size=[5, 10], color=["#0F172A", "#0284C7"], symbol=["circle", "diamond"]),
            )
        )
    fig.update_layout(
        title=dict(text=f"{meta['display_name']} — {lookback_hours}h History & +24h Forecast", font=dict(size=13, color="#0F172A")),
        yaxis_title=meta["unit"],
        xaxis_title="",
        height=300,
        margin=dict(l=40, r=18, t=42, b=28),
        legend=dict(orientation="h", yanchor="bottom", y=1.01, xanchor="right", x=1, font=dict(size=11)),
        plot_bgcolor="#FFFFFF",
        paper_bgcolor="#FFFFFF",
        font=dict(color="#334155"),
    )
    fig.update_xaxes(showgrid=True, gridcolor="#F1F5F9", zeroline=False)
    fig.update_yaxes(showgrid=True, gridcolor="#F1F5F9", zeroline=False)
    return fig


def _build_wind_polar(wind_dir: float, wind_speed: float) -> go.Figure:
    fig = go.Figure()
    fig.add_trace(
        go.Barpolar(
            r=[wind_speed],
            theta=[wind_dir],
            width=[24],
            marker_color="#0E4F6B",
            marker_line_color="#0F172A",
            marker_line_width=1.2,
            name="24h Wind",
        )
    )
    fig.update_layout(
        polar=dict(
            bgcolor="#F8FAFC",
            angularaxis=dict(direction="clockwise", rotation=90, dtick=45, gridcolor="#E2E8F0"),
            radialaxis=dict(visible=True, range=[0, max(35.0, wind_speed * 1.25)], gridcolor="#E2E8F0"),
        ),
        height=265,
        margin=dict(l=30, r=30, t=40, b=20),
        title=dict(text=f"Wind Vector · {wind_speed:.1f} km/h {degrees_to_compass(wind_dir)} ({wind_dir:.0f}°)", font=dict(size=13, color="#0F172A")),
        paper_bgcolor="#FFFFFF",
        showlegend=False,
    )
    return fig


# ==========================================
# LOAD DATA
# ==========================================
data = load_all_state()
features_df: pd.DataFrame = data["features"]
ledger_df: pd.DataFrame = data["ledger"]
calls_df: pd.DataFrame = data["calls"]
drift_df: pd.DataFrame = data["drift"]
alerts_df: pd.DataFrame = data["alerts"]
reports_df: pd.DataFrame = data["reports"]
agent_state: Dict[str, Any] = data["state"]
registry: Dict[str, Any] = data["registry"]
eda_summary: Dict[str, Any] = data["eda"]
shap_summary: Dict[str, Any] = data["shap"]
eval_df: pd.DataFrame = data["eval_df"]

# ==========================================
# SIDEBAR
# ==========================================
with st.sidebar:
    st.markdown('<div class="sb-brand">AgentWeather</div>', unsafe_allow_html=True)
    st.markdown(f'<div class="sb-sub">Haal-e-Mausam · {CITY_NAME}, {COUNTRY}</div>', unsafe_allow_html=True)
    st.divider()

    st.markdown('<div class="sb-section">System Status</div>', unsafe_allow_html=True)
    n_models = len(registry.get("models", {}))
    n_drifted = int(drift_df["drifted"].sum()) if (not drift_df.empty and "drifted" in drift_df.columns) else 0
    n_drifted_runs = int(drift_df.loc[drift_df["drifted"] == True, "run_id"].nunique()) if (not drift_df.empty and "drifted" in drift_df.columns and "run_id" in drift_df.columns) else 0  # noqa: E712
    n_total_calls = len(calls_df)
    n_failures = int((calls_df["status"] != "success").sum()) if (not calls_df.empty and "status" in calls_df.columns) else 0
    st.markdown(f"Features rows: **{len(features_df):,}**")
    st.markdown(f"Champion models: **{n_models}** *(6 metrics)*")
    st.markdown(f"Forecast ledger: **{len(ledger_df):,}** entries")
    st.markdown(f"Alerts logged: **{len(alerts_df):,}**")
    st.markdown(f"Drifted checks: **{n_drifted}** *({n_drifted_runs} runs)*")
    st.markdown(f"LLM fallback/errors: **{n_failures}** */ {n_total_calls} calls*")
    st.caption("9 sub-targets cover 6 core metrics (incl. rain prob & wind sin/cos). Drift checks = per-feature x detector.")
    st.divider()

    st.markdown('<div class="sb-section">Controls</div>', unsafe_allow_html=True)
    lookback_hours = st.slider("Chart lookback (hours)", min_value=48, max_value=336, value=120, step=24)

    if st.button("Refresh Data", width="stretch"):
        st.cache_data.clear()
        st.rerun()

    if st.button("Run Agent Cycle", width="stretch"):
        with st.spinner("Running LangGraph pipeline (Forecast -> Alert -> Drift -> Report)..."):
            try:
                from src.agents.graph import execute_agent_cycle

                execute_agent_cycle(run_mode="manual", force_report=True, sync_hopsworks=False)
                st.cache_data.clear()
                st.success("Agent cycle complete.")
                st.rerun()
            except Exception as exc:
                st.error(
                    f"Unable to run live cycle in this environment ({type(exc).__name__}). "
                    "Automated runs execute on GitHub Actions (Python 3.11) and sync here automatically."
                )
                with st.expander("Technical details"):
                    st.code(str(exc))


# ==========================================
# HERO HEADER
# ==========================================
forecasts = agent_state.get("forecasts", {})
current_obs = agent_state.get("current_observations", {})
forecast_models = agent_state.get("forecast_models", {})
# Sort strictly by latest observation / forecast timestamps (no hardcoded date filter)
latest_store_ts = str(features_df["timestamp"].max()) if (not features_df.empty and "timestamp" in features_df.columns) else None
latest_ledger_target_ts = None
if not ledger_df.empty and "target_timestamp" in ledger_df.columns:
    latest_ledger_target_ts = str(ledger_df.sort_values("target_timestamp", ascending=False)["target_timestamp"].iloc[0])

feat_ts_str = agent_state.get("feature_timestamp") or latest_store_ts
target_ts_str = agent_state.get("target_timestamp") or latest_ledger_target_ts
if latest_store_ts and feat_ts_str:
    try:
        if pd.to_datetime(latest_store_ts, utc=True) > pd.to_datetime(feat_ts_str, utc=True):
            feat_ts_str = latest_store_ts
    except Exception:
        pass
run_id = agent_state.get("run_id", "—")

st.markdown(
    f"""
    <div class="hero-banner">
      <div class="hero-eyebrow"><span class="live-dot"></span> LIVE &nbsp;·&nbsp; {CITY_NAME.upper()}, {COUNTRY.upper()} &nbsp;·&nbsp; 24H HORIZON</div>
      <div class="hero-title">AgentWeather — {CITY_NAME} Weather &amp; AQI Forecast</div>
      <div class="hero-desc">Haal-e-Mausam · Automated Multi-Metric Forecasting &amp; LangGraph Agentic Reasoning</div>
      <div class="hero-meta-row">
        <span class="hero-pill"><b>Observed:</b> {_fmt_local(feat_ts_str)}</span>
        <span class="hero-pill"><b>Valid:</b> {_fmt_local(target_ts_str)}</span>
        <span class="hero-pill"><b>Run:</b> {run_id}</span>
      </div>
    </div>
    """,
    unsafe_allow_html=True,
)

if features_df.empty or not forecasts:
    st.warning(
        "No forecast state found yet. Run the backfill, training, and agent cycle first:\n\n"
        "```bash\npython -m src.pipelines.backfill --no-hopsworks\n"
        "python -m src.pipelines.train --no-hopsworks --skip-lstm\n"
        "python -m src.run_agents --mode daily --force-report --no-hopsworks\n```"
    )
    st.stop()

# ==========================================
# TOP KPI ROW — ALL 6 METRICS (+24H)
# ==========================================
st.markdown(
    '<div class="section-kicker">Forecast Summary</div>'
    '<div class="section-title">24-Hour Ahead Outlook — All 6 Core Metrics</div>',
    unsafe_allow_html=True,
)

aqi_val = forecasts.get("us_aqi")
temp_val = forecasts.get("temperature_2m")
precip_val = forecasts.get("precipitation")
prob_val = forecasts.get("precipitation_probability")
hum_val = forecasts.get("relative_humidity_2m")
uv_val = forecasts.get("uv_index")
wind_val = forecasts.get("wind_speed_10m")
wdir_val = forecasts.get("wind_direction_10m")


def _delta_str(metric: str, val: float | None, unit: str, decimals: int = 1) -> str:
    cur = current_obs.get(metric)
    if val is None or cur is None:
        return "Current: —"
    diff = val - cur
    sign = "+" if diff > 0 else ""
    u = f" {unit}" if unit else ""
    return f"{sign}{diff:.{decimals}f}{u} vs current ({cur:.{decimals}f})"


def _model_badge(metric: str) -> str:
    info = forecast_models.get(metric, {})
    m = info.get("model_name", "champion")
    v = info.get("version", 1)
    return f"{m} · v{v}"


card_specs = [
    ("AQI (US)", f"{aqi_val:.0f}" if aqi_val is not None else "—", f"{_aqi_category(aqi_val or 0)} · {_delta_str('us_aqi', aqi_val, '', 0)}", _model_badge("us_aqi")),
    ("TEMP (2M)", f"{temp_val:.1f}°C" if temp_val is not None else "—", _delta_str("temperature_2m", temp_val, "°C", 1), _model_badge("temperature_2m")),
    ("PRECIPITATION", f"{precip_val:.2f} mm" if precip_val is not None else "—", f"Rain probability: {prob_val:.0f}%" if prob_val is not None else "Rain probability: —", _model_badge("precipitation")),
    ("HUMIDITY", f"{hum_val:.0f}%" if hum_val is not None else "—", _delta_str("relative_humidity_2m", hum_val, "%", 0), _model_badge("relative_humidity_2m")),
    ("UV INDEX", f"{uv_val:.2f}" if uv_val is not None else "—", _delta_str("uv_index", uv_val, "UV", 2), _model_badge("uv_index")),
    ("WIND (10M)", f"{wind_val:.1f} km/h" if wind_val is not None else "—", f"Direction: {degrees_to_compass(wdir_val or 0)} ({wdir_val:.0f}°)" if wdir_val is not None else "Direction: —", _model_badge("wind_speed_10m")),
]

for row_specs in (card_specs[:3], card_specs[3:]):
    cols = st.columns(3)
    for col, (lbl, val, meta, badge) in zip(cols, row_specs):
        with col:
            st.markdown(
                f"""
                <div class="kpi-card">
                  <div class="kpi-top">
                    <span class="kpi-label">{lbl}</span>
                    <span class="badge-model">{badge}</span>
                  </div>
                  <div class="kpi-value">{val}</div>
                  <div class="kpi-meta">{meta}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )

st.write("")

# ==========================================
# MAIN NAVIGATION TABS
# ==========================================
tab_report, tab_activity, tab_models, tab_eda, tab_drift = st.tabs([
    "Report & Trends",
    "Agents & Alerts",
    "Models & SHAP",
    "EDA",
    "Drift & Logs",
])

# ------------------------------------------
# TAB 1: NEWS-STYLE REPORT & TRENDS
# ------------------------------------------
with tab_report:
    left, right = st.columns([1.25, 1.0])
    with left:
        st.markdown("#### Broadcast Weather Report")
        if not reports_df.empty:
            reports_sorted = reports_df.sort_values("timestamp", ascending=False).reset_index(drop=True)
            options = [
                f"{_fmt_local(r['timestamp'])} ({r['alert_count']} alerts · {r['generated_by']})"
                for _, r in reports_sorted.iterrows()
            ]
            chosen_idx = st.selectbox("Select broadcast edition", range(len(options)), format_func=lambda i: options[i])
            rep = reports_sorted.iloc[chosen_idx]
            st.markdown(f'<div class="report-box">{rep["report_markdown"]}</div>', unsafe_allow_html=True)
            st.caption(
                f"Report ID: `{rep['report_id']}` · Source: `{rep['generated_by']}` · Status: `{rep['status']}` · Target: {_fmt_local(rep['target_timestamp'])}"
            )
        else:
            st.info("No weather report generated yet. Click **Run Local Agent Cycle** in the sidebar.")

    with right:
        st.markdown("#### Forecast Wind Compass")
        if wind_val is not None and wdir_val is not None:
            st.plotly_chart(_build_wind_polar(float(wdir_val), float(wind_val)), width="stretch")
        st.markdown("#### Recent Forecast Ledger")
        if not ledger_df.empty:
            latest_l = ledger_df.sort_values("issued_at", ascending=False).head(8)[
                ["metric", "forecast_value", "current_value", "model_name", "target_timestamp"]
            ].copy()
            latest_l["target_timestamp"] = latest_l["target_timestamp"].apply(_fmt_local)
            st.dataframe(latest_l, width="stretch", hide_index=True)

    st.divider()
    st.markdown("#### Interactive Metric Trajectories (+24h Projection)")
    t1, t2 = st.columns(2)
    with t1:
        st.plotly_chart(_build_trend_figure(features_df, "us_aqi", aqi_val, target_ts_str, lookback_hours), width="stretch")
        st.plotly_chart(_build_trend_figure(features_df, "precipitation", precip_val, target_ts_str, lookback_hours), width="stretch")
        st.plotly_chart(_build_trend_figure(features_df, "uv_index", uv_val, target_ts_str, lookback_hours), width="stretch")
    with t2:
        st.plotly_chart(_build_trend_figure(features_df, "temperature_2m", temp_val, target_ts_str, lookback_hours), width="stretch")
        st.plotly_chart(_build_trend_figure(features_df, "relative_humidity_2m", hum_val, target_ts_str, lookback_hours), width="stretch")
        st.plotly_chart(_build_trend_figure(features_df, "wind_speed_10m", wind_val, target_ts_str, lookback_hours), width="stretch")

# ------------------------------------------
# TAB 2: AGENT ACTIVITY & ALERTS
# ------------------------------------------
with tab_activity:
    a_left, a_right = st.columns([1.4, 1.0])
    with a_left:
        st.markdown("#### Active & Historical Hazard Alerts")
        if alerts_df.empty:
            st.success("No hazardous weather or air-quality thresholds have been triggered.")
        else:
            sev_filter = st.multiselect("Filter severity", ["critical", "warning", "watch"], default=["critical", "warning", "watch"])
            shown = alerts_df.sort_values("timestamp", ascending=False)
            if sev_filter:
                shown = shown[shown["severity"].isin(sev_filter)]
            for _, row in shown.head(20).iterrows():
                sev = str(row["severity"]).lower()
                st.markdown(
                    f"""
                    <div class="alert-{sev}">
                      <span class="sev-pill sev-{sev}">{sev}</span>
                      &nbsp;<strong>{row['title']}</strong>
                      <span style="color:#475569; font-size:0.84rem;"> · {row['forecast_value']} {row['unit']} (rule: {row['threshold']}) · {_fmt_local(row['timestamp'])}</span>
                      <div style="margin-top:0.5rem; font-size:0.9rem;">
                        <b>General Public:</b> {row['general_public']}<br/>
                        <b>Sensitive Groups:</b> {row['sensitive_groups']}<br/>
                        <b>Outdoor Workers:</b> {row['outdoor_workers']}
                      </div>
                      <div style="margin-top:0.35rem; font-size:0.75rem; color:#64748B;">
                        Generated by <code>{row['generated_by']}</code> · status: <code>{row['status']}</code>
                      </div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

    with a_right:
        st.markdown("#### Latest LangGraph Execution Trace")
        trace = agent_state.get("execution_trace", [])
        if trace:
            for idx, step in enumerate(trace, 1):
                st.markdown(
                    f'<div class="trace-item"><span class="trace-step">Step {idx}</span>{step}</div>',
                    unsafe_allow_html=True,
                )
        else:
            st.caption("No trace recorded yet.")

        st.markdown("#### Agent Graph Architecture")
        st.code(
            "START\n"
            "  └─▶ forecast_agent      (Feature Store + Registry -> Forecast Ledger)\n"
            "        └─▶ alert_agent   (Fixed Hazard Rules -> Audience Advisories)\n"
            "              └─▶ drift_agent (PSI + KS Data Drift & RMSE Model Drift)\n"
            "                    ├─▶ weather_report_agent (daily / on alert)\n"
            "                    └─▶ END",
            language="text",
        )
        if agent_state.get("retrain_triggered"):
            st.warning(f"**Retrain Trigger Flagged:** {agent_state.get('retrain_reason', 'Drift threshold exceeded')}")
        else:
            st.success("Drift Agent: no retraining currently triggered.")

# ------------------------------------------
# TAB 3: MODELS & SHAP EXPLAINABILITY
# ------------------------------------------
with tab_models:
    st.markdown("#### Champion Model Registry (24h Horizon)")
    if registry.get("models"):
        reg_rows = []
        for tgt, info in registry["models"].items():
            reg_rows.append({
                "Target": tgt,
                "Champion Model": info["model_name"],
                "Family": info["family"],
                "Version": f"v{info['version']}",
                "Val RMSE": info["val_metrics"]["rmse"],
                "Test RMSE": info["test_metrics"]["rmse"],
                "Test MAE": info["test_metrics"]["mae"],
                "Test R²": info["test_metrics"]["r2"],
                "Trained At": _fmt_local(info.get("trained_at")),
            })
        st.dataframe(pd.DataFrame(reg_rows), width="stretch", hide_index=True)

    wind_eval = registry.get("wind_direction_circular_test_eval", [])
    if wind_eval:
        st.markdown("##### Circular Wind Direction Error (Degrees, Lower is Better)")
        st.dataframe(pd.DataFrame(wind_eval).sort_values("rmse_deg"), width="stretch", hide_index=True)

    cmp_img = TRAINING_DIR / "model_comparison_rmse.png"
    if cmp_img.exists():
        st.image(str(cmp_img), caption="Multi-Family Test RMSE Comparison (vs Naive 24h Baseline)", width="stretch")

    if not eval_df.empty:
        with st.expander("Full Multi-Family Evaluation Table (RMSE, MAE, R²)", expanded=False):
            st.dataframe(eval_df, width="stretch", hide_index=True)

    st.divider()
    st.markdown("#### SHAP Model Explainability")
    if shap_summary:
        shap_target = st.selectbox(
            "Select metric to inspect SHAP feature drivers",
            list(shap_summary.keys()),
            format_func=lambda k: shap_summary[k]["display_name"],
        )
        info = shap_summary[shap_target]
        st.caption(f"Explainer source: `{info['explainer_source']}` · Sample size: **{info['sample_size']}** recent hours")
        c1, c2 = st.columns(2)
        bar_img = SHAP_DIR / f"shap_bar_{shap_target}.png"
        sum_img = SHAP_DIR / f"shap_summary_{shap_target}.png"
        with c1:
            if bar_img.exists():
                st.image(str(bar_img), width="stretch")
        with c2:
            if sum_img.exists():
                st.image(str(sum_img), width="stretch")
        st.dataframe(pd.DataFrame(info["top_features"]), width="stretch", hide_index=True)
    else:
        st.info("SHAP artifacts not generated yet. Run `python -m src.analysis.explain`.")

# ------------------------------------------
# TAB 4: EDA INSIGHTS
# ------------------------------------------
with tab_eda:
    st.markdown("#### Exploratory Data Analysis — Karachi Historical Archive")
    if eda_summary:
        hl = eda_summary.get("highlights", {})
        ec1, ec2, ec3, ec4 = st.columns(4)
        ec1.metric("Total Hourly Records", f"{eda_summary.get('total_rows', 0):,}")
        ec2.metric("Rain Hours (>0.05mm)", f"{hl.get('rain_hour_pct', 0):.2f}%")
        ec3.metric("AQI > 100 Hours", f"{hl.get('aqi_unhealthy_sensitive_hours_gt_100', 0):,}")
        ec4.metric("High UV (≥6) Hours", f"{hl.get('high_uv_hours_ge_6', 0):,}")

        stats_rows = []
        for k, m in eda_summary.get("metrics", {}).items():
            stats_rows.append({
                "Metric": m["display_name"],
                "Unit": m["unit"],
                "Mean": m["mean"],
                "Std": m["std"],
                "Min": m["min"],
                "Median": m["median"],
                "P95": m["p95"],
                "Max": m["max"],
                "Raw Missing %": m["raw_missing_pct"],
                "IQR Outliers %": m["iqr_outlier_pct"],
                "Peak Hour (PKT)": m["peak_hour_pkt"],
            })
        st.dataframe(pd.DataFrame(stats_rows), width="stretch", hide_index=True)

    chart_files = [
        ("distributions_overview.png", "Metric Distributions (Histograms & KDE)"),
        ("diurnal_seasonal_profiles.png", "Diurnal Cycle (PKT) by Karachi Season"),
        ("correlation_heatmap.png", "Pearson Correlation Matrix"),
        ("monthly_trends.png", "Monthly Climate & AQI Evolution"),
        ("wind_rose_karachi.png", "Karachi Polar Wind Rose (Arabian Sea Breeze)"),
    ]
    for fname, cap in chart_files:
        p = EDA_DIR / fname
        if p.exists():
            st.image(str(p), caption=cap, width="stretch")

# ------------------------------------------
# TAB 5: DRIFT EVENTS & AGENT CALL / FAILURE LOGS
# ------------------------------------------
with tab_drift:
    st.markdown("#### Drift Monitoring (Data Drift: PSI & KS-test · Model Drift: RMSE Ratio)")
    if not drift_df.empty:
        dc1, dc2, dc3, dc4 = st.columns(4)
        dc1.metric("Total Drift Checks", f"{len(drift_df):,}")
        dc2.metric("Drifted Signals", f"{int(drift_df['drifted'].sum()):,}")
        drifted_runs = int(drift_df.loc[drift_df["drifted"] == True, "run_id"].nunique()) if "run_id" in drift_df.columns else 0  # noqa: E712
        total_runs = int(drift_df["run_id"].nunique()) if "run_id" in drift_df.columns else 0
        dc3.metric("Drifted Runs", f"{drifted_runs} / {total_runs}")
        model_drift_cnt = int((drift_df["drift_type"] == "model_drift").sum()) if "drift_type" in drift_df.columns else 0
        dc4.metric("Model Drift Checks", f"{model_drift_cnt:,}")

        # Visualize latest PSI scores
        latest_psi = drift_df[drift_df["detector"] == "PSI"].sort_values("timestamp").drop_duplicates(subset=["metric"], keep="last")
        if not latest_psi.empty:
            fig_psi = go.Figure()
            colors = ["#B91C1C" if d else "#0E4F6B" for d in latest_psi["drifted"]]
            fig_psi.add_trace(
                go.Bar(x=latest_psi["metric"], y=latest_psi["score"], marker_color=colors, name="PSI Score")
            )
            fig_psi.add_hline(y=0.25, line_dash="dash", line_color="#B91C1C", annotation_text="Threshold (0.25)")
            fig_psi.update_layout(
                title=dict(text="Latest Population Stability Index (PSI) by Feature", font=dict(size=13, color="#0F172A")),
                yaxis_title="PSI",
                height=320,
                plot_bgcolor="#FFFFFF",
                paper_bgcolor="#FFFFFF",
                font=dict(color="#334155"),
            )
            st.plotly_chart(fig_psi, width="stretch")

        only_drifted = st.checkbox("Show drifted events only", value=False)
        d_view = drift_df.sort_values("timestamp", ascending=False)
        if only_drifted:
            d_view = d_view[d_view["drifted"] == True]  # noqa: E712
        st.dataframe(d_view, width="stretch", hide_index=True)
    else:
        st.info("No drift events logged yet.")

    st.divider()
    st.markdown("#### Agent Call Log & LLM Failure / Fallback Log")
    if not calls_df.empty:
        c_total = len(calls_df)
        c_ok = int((calls_df["status"] == "success").sum())
        c_fail = c_total - c_ok
        cc1, cc2, cc3 = st.columns(3)
        cc1.metric("Total LLM Calls", f"{c_total:,}")
        cc2.metric("Succeeded", f"{c_ok:,}")
        cc3.metric("Fallback / Failed Calls", f"{c_fail:,}")

        tab_all, tab_fail = st.tabs(["All Agent Calls", "Failure / Fallback Log"])
        with tab_all:
            st.dataframe(calls_df.sort_values("timestamp", ascending=False), width="stretch", hide_index=True)
        with tab_fail:
            fails = calls_df[calls_df["status"] != "success"].sort_values("timestamp", ascending=False)
            if fails.empty:
                st.success("Zero LLM failures or fallbacks recorded.")
            else:
                fail_cols = [c for c in ["timestamp", "run_id", "agent_name", "model_used", "status", "latency_ms", "error_message"] if c in fails.columns]
                st.dataframe(fails[fail_cols], width="stretch", hide_index=True)
    else:
        st.info("No agent LLM calls logged yet.")
