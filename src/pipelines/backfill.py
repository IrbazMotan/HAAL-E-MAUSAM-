"""Historical Backfill Pipeline for AgentWeather (Karachi).

Reads the three existing raw historical CSVs (Open-Meteo Weather Archive,
Open-Meteo Historical Forecast Archive with UV & Rain Probability, and
Open-Meteo CAMS Air Quality), applies the exact same fusion, validation,
imputation, and feature-engineering logic used in live hourly ingestion,
shifts targets +24h ahead, and stores the feature matrix in the Feature Store.

The newest 24 hours have NaN targets and are reserved exclusively for forecasting.
"""

from __future__ import annotations

import json
import logging
from typing import Dict

import pandas as pd

from src.config import (
    ARTIFACTS_DIR,
    DIRECT_TARGETS,
    FORECAST_HORIZON_HOURS,
    RAW_AQI_CSV,
    RAW_FORECAST_CSV,
    RAW_WEATHER_CSV,
)
from src.features.build_lag_features import build_features_and_targets, get_model_feature_columns
from src.features.pipeline_utils import (
    fuse_weather_and_forecast_sources,
    impute_missing_values,
    validate_physical_ranges,
)
from src.storage.feature_store import FeatureStoreClient

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")
logger = logging.getLogger("agentweather.backfill")


def run_backfill(sync_hopsworks: bool = True) -> Dict:
    """Execute full historical backfill and return summary metadata."""
    logger.info("Loading raw historical CSV datasets for Karachi...")
    weather_raw = pd.read_csv(RAW_WEATHER_CSV)
    forecast_raw = pd.read_csv(RAW_FORECAST_CSV) if RAW_FORECAST_CSV.exists() else None
    aqi_raw = pd.read_csv(RAW_AQI_CSV) if RAW_AQI_CSV.exists() else None

    logger.info("Fusing & time-aligning sources into hourly UTC records...")
    fused = fuse_weather_and_forecast_sources(weather_raw, forecast_raw, aqi_raw)

    logger.info("Validating physical ranges...")
    validated, invalid_counts = validate_physical_ranges(fused)

    # Filter to period where AQI and UV are actually observed (2022-08-05 onward)
    valid_aqi_start = validated.loc[validated["us_aqi"].notna(), "timestamp"].min()
    if pd.notna(valid_aqi_start):
        logger.info("Trimming pre-AQI period; keeping records from %s onward.", valid_aqi_start)
        validated = validated.loc[validated["timestamp"] >= valid_aqi_start].reset_index(drop=True)

    logger.info("Applying documented missing-value imputation strategy...")
    imputed, imputed_counts = impute_missing_values(validated)

    logger.info("Engineering time, cyclical, lag, diff, rolling & domain features...")
    features_df = build_features_and_targets(imputed, include_targets=True, horizon=FORECAST_HORIZON_HOURS)

    # Save raw observations & feature matrix
    store = FeatureStoreClient()
    logger.info("Saving %d fused observations and %d feature rows...", len(imputed), len(features_df))
    store.save_raw_observations(imputed, sync_hopsworks=sync_hopsworks)
    store.save_features(features_df, overwrite_local=True, sync_hopsworks=sync_hopsworks)

    feature_cols = get_model_feature_columns(features_df)
    target_counts = {
        t: int(features_df[f"target_{t}"].notna().sum())
        for t in DIRECT_TARGETS
        if f"target_{t}" in features_df.columns
    }
    forecast_only_rows = int(features_df["target_temperature_2m"].isna().sum())

    summary = {
        "rows_total": int(len(features_df)),
        "columns_total": int(len(features_df.columns)),
        "model_feature_count": int(len(feature_cols)),
        "timestamp_start": str(features_df["timestamp"].min()),
        "timestamp_end": str(features_df["timestamp"].max()),
        "invalid_values_caught": invalid_counts,
        "imputed_values": imputed_counts,
        "target_non_null_counts": target_counts,
        "forecast_only_tail_rows": forecast_only_rows,
        "hopsworks_synced": bool(store.hopsworks_connected),
    }

    out_path = ARTIFACTS_DIR / "backfill_summary.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    logger.info("Backfill complete: %d rows, %d features (%d forecast-only tail rows).", len(features_df), len(feature_cols), forecast_only_rows)
    return summary


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Backfill Karachi historical weather & AQI features.")
    parser.add_argument("--no-hopsworks", action="store_true", help="Skip syncing to Hopsworks.")
    args = parser.parse_args()
    run_backfill(sync_hopsworks=not args.no_hopsworks)
