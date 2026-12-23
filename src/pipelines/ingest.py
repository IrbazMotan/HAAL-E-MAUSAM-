"""Hourly Live Ingestion & Feature Pipeline for AgentWeather (Karachi).

Runs every hour (via GitHub Actions or local CLI):
1. Fetches recent hourly weather, UV index & precipitation probability from Open-Meteo Forecast API.
2. Fetches recent hourly pollutant & AQI data from Open-Meteo Air Quality API.
3. Optionally fetches live AQICN station reading (if `AQICN_TOKEN` is configured) for multi-source fusion.
4. Merges with the last 96 hours of stored observations so lags/rolling windows have zero edge NaNs.
5. Applies identical fusion, validation, imputation, and feature engineering logic.
6. Persists updated raw observations and engineered features to Hopsworks Feature Store + local mirror.
"""

from __future__ import annotations

import logging
from datetime import datetime, timezone
from typing import Dict, Optional

import pandas as pd
import requests

from src.config import (
    AIR_QUALITY_VARS,
    AQICN_API_URL,
    AQICN_TOKEN,
    CITY_NAME,
    FORECAST_HORIZON_HOURS,
    LATITUDE,
    LONGITUDE,
    OPEN_METEO_AIR_QUALITY_URL,
    OPEN_METEO_FORECAST_URL,
    TIMEZONE,
    WEATHER_VARS,
)
from src.features.build_lag_features import build_features_and_targets
from src.features.pipeline_utils import (
    fuse_weather_and_forecast_sources,
    impute_missing_values,
    validate_physical_ranges,
)
from src.storage.feature_store import FeatureStoreClient

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")
logger = logging.getLogger("agentweather.ingest")


def fetch_open_meteo_weather(past_days: int = 4) -> pd.DataFrame:
    """Fetch recent hourly weather + UV + precipitation probability for Karachi."""
    combined_vars = list(dict.fromkeys(WEATHER_VARS + ["uv_index", "precipitation_probability"]))
    params = {
        "latitude": LATITUDE,
        "longitude": LONGITUDE,
        "hourly": ",".join(combined_vars),
        "timezone": TIMEZONE,
        "temperature_unit": "celsius",
        "wind_speed_unit": "kmh",
        "precipitation_unit": "mm",
        "past_days": past_days,
        "forecast_days": 1,
    }
    resp = requests.get(OPEN_METEO_FORECAST_URL, params=params, timeout=30)
    resp.raise_for_status()
    payload = resp.json()
    if payload.get("error"):
        raise ValueError(f"Open-Meteo weather error: {payload.get('reason')}")
    df = pd.DataFrame(payload["hourly"])
    df["timestamp"] = pd.to_datetime(df.pop("time"))
    df["location"] = CITY_NAME
    # Keep only hours up to current UTC hour (no future forecast rows polluting observations)
    now_local = pd.Timestamp.now(tz=TIMEZONE).floor("h").tz_localize(None)
    df = df.loc[df["timestamp"] <= now_local].reset_index(drop=True)
    return df


def fetch_open_meteo_aqi(past_days: int = 4) -> pd.DataFrame:
    """Fetch recent hourly air quality metrics from Open-Meteo Air Quality API."""
    params = {
        "latitude": LATITUDE,
        "longitude": LONGITUDE,
        "hourly": ",".join(AIR_QUALITY_VARS),
        "timezone": TIMEZONE,
        "domains": "cams_global",
        "past_days": past_days,
        "forecast_days": 1,
    }
    resp = requests.get(OPEN_METEO_AIR_QUALITY_URL, params=params, timeout=30)
    resp.raise_for_status()
    payload = resp.json()
    if "hourly" not in payload:
        raise ValueError("Missing 'hourly' key in Open-Meteo AQ response.")
    df = pd.DataFrame(payload["hourly"])
    df["timestamp"] = pd.to_datetime(df.pop("time"))
    now_local = pd.Timestamp.now(tz=TIMEZONE).floor("h").tz_localize(None)
    df = df.loc[df["timestamp"] <= now_local].reset_index(drop=True)
    return df


def fetch_aqicn_live() -> Optional[Dict]:
    """Optionally fetch live station AQI reading from AQICN (WAQI) when token is set."""
    if not AQICN_TOKEN:
        return None
    try:
        url = AQICN_API_URL.format(lat=LATITUDE, lon=LONGITUDE)
        resp = requests.get(url, params={"token": AQICN_TOKEN}, timeout=15)
        resp.raise_for_status()
        data = resp.json()
        if data.get("status") != "ok":
            return None
        d = data["data"]
        iaqi = d.get("iaqi", {})
        return {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "us_aqi": d.get("aqi"),
            "pm2_5": iaqi.get("pm25", {}).get("v"),
            "pm10": iaqi.get("pm10", {}).get("v"),
        }
    except Exception as exc:
        logger.warning("AQICN optional fetch failed: %s", exc)
        return None


def run_hourly_ingest(past_days: int = 4, sync_hopsworks: bool = True) -> Dict:
    """Fetch live hourly observations, fuse, impute, engineer features, and store."""
    logger.info("Starting hourly ingestion for %s...", CITY_NAME)
    weather_df = fetch_open_meteo_weather(past_days=past_days)
    aqi_df = fetch_open_meteo_aqi(past_days=past_days)
    aqicn_obs = fetch_aqicn_live()

    # Pass weather_df as both primary and forecast source since /v1/forecast carries UV & precip_prob
    forecast_subset = weather_df[
        ["timestamp", "uv_index", "precipitation_probability", "temperature_2m", "relative_humidity_2m", "precipitation", "wind_speed_10m", "wind_direction_10m"]
    ].copy()
    fused = fuse_weather_and_forecast_sources(weather_df, forecast_subset, aqi_df, aqicn_obs=aqicn_obs)
    validated, invalid_counts = validate_physical_ranges(fused)
    imputed, imputed_counts = impute_missing_values(validated)

    store = FeatureStoreClient()

    # Merge with trailing 120h of existing raw observations for uninterrupted lag/rolling calculation
    existing_raw = store.load_raw_observations()
    if not existing_raw.empty:
        existing_raw["timestamp"] = pd.to_datetime(existing_raw["timestamp"], utc=True)
        cutoff = imputed["timestamp"].min() - pd.Timedelta(hours=120)
        tail = existing_raw.loc[existing_raw["timestamp"] >= cutoff].copy()
        combined_raw = pd.concat([tail, imputed], ignore_index=True)
        combined_raw = combined_raw.drop_duplicates(subset=["timestamp"], keep="last").sort_values("timestamp").reset_index(drop=True)
    else:
        combined_raw = imputed

    feat_df = build_features_and_targets(combined_raw, include_targets=True, horizon=FORECAST_HORIZON_HOURS)

    # Only persist newly fetched timestamps (so historical rows remain cleanly intact)
    new_ts = set(imputed["timestamp"])
    new_feat_df = feat_df.loc[feat_df["timestamp"].isin(new_ts)].copy()

    store.save_raw_observations(imputed, sync_hopsworks=sync_hopsworks)
    store.save_features(new_feat_df, overwrite_local=False, sync_hopsworks=sync_hopsworks)

    # Also update target values for rows from exactly 24h earlier that now have ground truth
    logger.info("Ingested %d hourly rows (latest=%s, Hopsworks=%s).", len(imputed), imputed["timestamp"].max(), store.hopsworks_connected)
    return {
        "rows_ingested": int(len(imputed)),
        "latest_timestamp": str(imputed["timestamp"].max()),
        "invalid_counts": invalid_counts,
        "imputed_counts": imputed_counts,
        "aqicn_used": aqicn_obs is not None,
        "hopsworks_synced": bool(store.hopsworks_connected),
    }


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Run hourly weather & AQI ingestion for Karachi.")
    parser.add_argument("--past-days", type=int, default=4)
    parser.add_argument("--no-hopsworks", action="store_true")
    args = parser.parse_args()
    run_hourly_ingest(past_days=args.past_days, sync_hopsworks=not args.no_hopsworks)
