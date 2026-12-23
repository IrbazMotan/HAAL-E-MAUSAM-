"""Central configuration for AgentWeather (Haal-e-Mausam) — Karachi 24h Forecasting System."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Dict, List

from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parents[1]
load_dotenv(PROJECT_ROOT / ".env")

# ==========================================
# 1. LOCATION & TIMEZONE
# ==========================================
CITY_NAME = "Karachi"
COUNTRY = "Pakistan"
LATITUDE = 24.8607
LONGITUDE = 67.0011
TIMEZONE = "Asia/Karachi"
FORECAST_HORIZON_HOURS = 24

# ==========================================
# 2. DATA SOURCES
# ==========================================
OPEN_METEO_ARCHIVE_URL = "https://archive-api.open-meteo.com/v1/archive"
OPEN_METEO_HISTORICAL_FORECAST_URL = "https://historical-forecast-api.open-meteo.com/v1/forecast"
OPEN_METEO_FORECAST_URL = "https://api.open-meteo.com/v1/forecast"
OPEN_METEO_AIR_QUALITY_URL = "https://air-quality-api.open-meteo.com/v1/air-quality"
AQICN_API_URL = "https://api.waqi.info/feed/geo:{lat};{lon}/"

WEATHER_VARS = [
    "temperature_2m",
    "relative_humidity_2m",
    "dew_point_2m",
    "apparent_temperature",
    "precipitation",
    "rain",
    "pressure_msl",
    "surface_pressure",
    "cloud_cover",
    "wind_speed_10m",
    "wind_direction_10m",
    "wind_gusts_10m",
    "shortwave_radiation",
    "is_day",
]

FORECAST_VARS = [
    "precipitation_probability",
    "uv_index",
    "temperature_2m",
    "relative_humidity_2m",
    "precipitation",
    "wind_speed_10m",
    "wind_direction_10m",
]

AIR_QUALITY_VARS = [
    "us_aqi",
    "european_aqi",
    "pm2_5",
    "pm10",
]

# ==========================================
# 3. PROJECT PATHS
# ==========================================
DATA_DIR = PROJECT_ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
STORE_DIR = DATA_DIR / "store"
MODELS_DIR = PROJECT_ROOT / "models"
REGISTRY_DIR = MODELS_DIR / "registry"
ARTIFACTS_DIR = PROJECT_ROOT / "artifacts"
EDA_DIR = ARTIFACTS_DIR / "eda"
SHAP_DIR = ARTIFACTS_DIR / "shap"
TRAINING_DIR = ARTIFACTS_DIR / "training"

# Existing raw historical CSVs
RAW_WEATHER_CSV = RAW_DIR / "weather" / "karachi_weather_2021-11_to_2026-11.csv"
RAW_FORECAST_CSV = RAW_DIR / "weather" / "karachi_forecast_archive.csv"
RAW_AQI_CSV = RAW_DIR / "air_quality" / "karachi_air_quality_2022-08_to_2026-11.csv"

# Local feature store mirror files
FEATURES_PARQUET = STORE_DIR / "features.parquet"
RAW_OBS_PARQUET = STORE_DIR / "raw_observations.parquet"
FORECAST_LEDGER_PARQUET = STORE_DIR / "forecast_ledger.parquet"
AGENT_CALL_LOG_PARQUET = STORE_DIR / "agent_call_log.parquet"
DRIFT_LOG_PARQUET = STORE_DIR / "drift_log.parquet"
ALERTS_LOG_PARQUET = STORE_DIR / "alerts_log.parquet"
WEATHER_REPORTS_PARQUET = STORE_DIR / "weather_reports.parquet"
AGENT_STATE_JSON = STORE_DIR / "agent_state.json"

REGISTRY_JSON = REGISTRY_DIR / "registry.json"
REFERENCE_STATS_JSON = REGISTRY_DIR / "reference_stats.json"

for _d in [STORE_DIR, REGISTRY_DIR, EDA_DIR, SHAP_DIR, TRAINING_DIR]:
    _d.mkdir(parents=True, exist_ok=True)

# ==========================================
# 4. METRICS & PREDICTION TARGETS
# ==========================================
# All 6 user-facing metrics (represented by 8 modeled targets, with wind direction circularly encoded)
METRICS_META: Dict[str, Dict] = {
    "us_aqi": {
        "display_name": "Air Quality Index (US AQI)",
        "short_name": "AQI",
        "unit": "AQI",
        "group": "Air Quality Index",
        "clip_min": 0.0,
        "clip_max": 500.0,
        "decimals": 0,
    },
    "temperature_2m": {
        "display_name": "Temperature (2m)",
        "short_name": "Temperature",
        "unit": "°C",
        "group": "Temperature",
        "clip_min": -5.0,
        "clip_max": 55.0,
        "decimals": 1,
    },
    "precipitation": {
        "display_name": "Precipitation",
        "short_name": "Precipitation",
        "unit": "mm",
        "group": "Precipitation",
        "clip_min": 0.0,
        "clip_max": 150.0,
        "decimals": 2,
    },
    "precipitation_probability": {
        "display_name": "Rain Probability",
        "short_name": "Rain Prob.",
        "unit": "%",
        "group": "Precipitation",
        "clip_min": 0.0,
        "clip_max": 100.0,
        "decimals": 1,
    },
    "relative_humidity_2m": {
        "display_name": "Relative Humidity",
        "short_name": "Humidity",
        "unit": "%",
        "group": "Humidity",
        "clip_min": 0.0,
        "clip_max": 100.0,
        "decimals": 1,
    },
    "uv_index": {
        "display_name": "UV Index",
        "short_name": "UV Index",
        "unit": "UV",
        "group": "UV Index",
        "clip_min": 0.0,
        "clip_max": 15.0,
        "decimals": 2,
    },
    "wind_speed_10m": {
        "display_name": "Wind Speed (10m)",
        "short_name": "Wind Speed",
        "unit": "km/h",
        "group": "Wind",
        "clip_min": 0.0,
        "clip_max": 150.0,
        "decimals": 1,
    },
    "wind_direction_10m": {
        "display_name": "Wind Direction (10m)",
        "short_name": "Wind Dir.",
        "unit": "°",
        "group": "Wind",
        "clip_min": 0.0,
        "clip_max": 360.0,
        "decimals": 0,
    },
}

# Regression targets trained directly (wind direction uses sin/cos circular decomposition)
DIRECT_TARGETS: List[str] = [
    "us_aqi",
    "temperature_2m",
    "precipitation",
    "precipitation_probability",
    "relative_humidity_2m",
    "uv_index",
    "wind_speed_10m",
    "wind_dir_sin",
    "wind_dir_cos",
]

# User-facing forecast metric keys
DISPLAY_TARGETS: List[str] = list(METRICS_META.keys())

# Core continuous columns for drift detection
DRIFT_MONITORED_FEATURES: List[str] = [
    "us_aqi",
    "temperature_2m",
    "relative_humidity_2m",
    "precipitation",
    "precipitation_probability",
    "uv_index",
    "wind_speed_10m",
    "pm2_5",
    "pressure_msl",
    "dew_point_2m",
]

# ==========================================
# 5. PHYSICAL VALIDATION RANGES
# ==========================================
VALID_RANGES = {
    "temperature_2m": (-50, 60),
    "relative_humidity_2m": (0, 100),
    "dew_point_2m": (-60, 45),
    "apparent_temperature": (-60, 65),
    "precipitation": (0, 300),
    "rain": (0, 300),
    "precipitation_probability": (0, 100),
    "pressure_msl": (800, 1100),
    "surface_pressure": (800, 1100),
    "cloud_cover": (0, 100),
    "wind_speed_10m": (0, 200),
    "wind_direction_10m": (0, 360),
    "wind_gusts_10m": (0, 250),
    "shortwave_radiation": (0, 1500),
    "uv_index": (0, 18),
    "is_day": (0, 1),
    "us_aqi": (0, 500),
    "european_aqi": (0, 600),
    "pm2_5": (0, 1000),
    "pm10": (0, 2000),
}

# ==========================================
# 6. DRIFT THRESHOLDS
# ==========================================
PSI_WARNING_THRESHOLD = 0.20
PSI_DRIFT_THRESHOLD = 0.25
KS_ALPHA = 0.01
KS_STAT_THRESHOLD = 0.20
MODEL_DRIFT_RATIO_THRESHOLD = 1.35  # Recent RMSE > 1.35x validation RMSE triggers model drift
MIN_EVAL_SAMPLES_FOR_MODEL_DRIFT = 12

# ==========================================
# 7. EXTERNAL SERVICE CREDENTIALS
# ==========================================
HOPSWORKS_API_KEY = os.getenv("HOPSWORKS_API_KEY", "").strip()
HOPSWORKS_PROJECT = os.getenv("HOPSWORKS_PROJECT", "HAAL_E_MAUSAM").strip()
USE_HOPSWORKS = os.getenv("USE_HOPSWORKS", "true").strip().lower() in {"1", "true", "yes"}

GROQ_API_KEY = os.getenv("GROQ_API_KEY", "").strip()
GROQ_MODEL = os.getenv("GROQ_MODEL", "openai/gpt-oss-120b").strip()
GROQ_FALLBACK_MODEL = os.getenv("GROQ_FALLBACK_MODEL", "openai/gpt-oss-20b").strip()

AQICN_TOKEN = os.getenv("AQICN_TOKEN", "").strip()
GITHUB_TOKEN = os.getenv("GITHUB_TOKEN", "").strip()
GITHUB_REPOSITORY = os.getenv("GITHUB_REPOSITORY", "").strip()

# Hopsworks Feature Group names
FG_RAW_OBS = "karachi_raw_obs"
FG_FEATURES = "karachi_features_24h"
FG_FORECAST_LEDGER = "forecast_ledger"
FG_AGENT_CALL_LOG = "agent_call_log"
FG_DRIFT_LOG = "drift_log"
FG_ALERTS_LOG = "alerts_log"
FG_WEATHER_REPORTS = "weather_reports"
