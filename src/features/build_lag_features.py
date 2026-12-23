"""Vectorized feature engineering pipeline for AgentWeather (24h-ahead multi-metric forecasting).

Computes:
- Time-based features (local Karachi hour, day, day_of_week, month, year, day_of_year, is_weekend, season_code)
- Cyclical encodings (sin/cos of hour, day_of_year, day_of_week, wind_direction_10m)
- Lag features (1, 2, 3, 6, 12, 24, 48, 72 hours) for core variables
- Rate-of-change / diff features (1h, 3h, 6h, 24h)
- Rolling window statistics (6h, 24h, 72h mean, std, max, min where informative)
- Domain meteorological features (dew point depression, heat discomfort proxy, PM ratio, wind vectors)
- 24h-ahead targets (`target_<metric>`) shifted by -24 hours (newest 24h remain NaN for forecasting only)
"""

from __future__ import annotations

from typing import List, Tuple

import numpy as np
import pandas as pd

from src.config import DIRECT_TARGETS, FORECAST_HORIZON_HOURS, TIMEZONE

CORE_LAG_COLS = [
    "us_aqi",
    "temperature_2m",
    "relative_humidity_2m",
    "precipitation",
    "precipitation_probability",
    "uv_index",
    "wind_speed_10m",
    "pressure_msl",
    "dew_point_2m",
    "pm2_5",
    "pm10",
    "cloud_cover",
    "shortwave_radiation",
]

LAG_STEPS = [1, 2, 3, 6, 12, 24, 48, 72]
DIFF_STEPS = [1, 3, 6, 24]
ROLL_WINDOWS = [6, 24, 72]


def _encode_season(month: pd.Series) -> pd.Series:
    """Map Karachi month to numeric season code: 0=Winter, 1=Spring, 2=Monsoon, 3=Autumn."""
    conditions = [
        month.isin([12, 1, 2]),
        month.isin([3, 4, 5]),
        month.isin([6, 7, 8, 9]),
    ]
    return pd.Series(np.select(conditions, [0, 1, 2], default=3), index=month.index, dtype=np.int8)


def build_features_and_targets(
    df: pd.DataFrame,
    include_targets: bool = True,
    horizon: int = FORECAST_HORIZON_HOURS,
) -> pd.DataFrame:
    """Build full modeling feature matrix and optional 24h-ahead shifted targets."""
    out = df.copy().sort_values("timestamp").reset_index(drop=True)
    out["timestamp"] = pd.to_datetime(out["timestamp"], utc=True)

    new_cols = {}

    # 1. Local time features (Karachi PKT = UTC+5)
    local_ts = out["timestamp"].dt.tz_convert(TIMEZONE)
    hour = local_ts.dt.hour
    day = local_ts.dt.day
    dow = local_ts.dt.dayofweek
    month = local_ts.dt.month
    year = local_ts.dt.year
    doy = local_ts.dt.dayofyear
    woy = local_ts.dt.isocalendar().week.astype(np.int16)

    new_cols["hour"] = hour.astype(np.int8)
    new_cols["day"] = day.astype(np.int8)
    new_cols["day_of_week"] = dow.astype(np.int8)
    new_cols["month"] = month.astype(np.int8)
    new_cols["year"] = year.astype(np.int16)
    new_cols["day_of_year"] = doy.astype(np.int16)
    new_cols["week_of_year"] = woy
    new_cols["is_weekend"] = (dow >= 5).astype(np.int8)
    new_cols["season_code"] = _encode_season(month)

    # 2. Cyclical calendar encodings
    new_cols["hour_sin"] = np.sin(2 * np.pi * hour / 24.0)
    new_cols["hour_cos"] = np.cos(2 * np.pi * hour / 24.0)
    new_cols["doy_sin"] = np.sin(2 * np.pi * doy / 365.25)
    new_cols["doy_cos"] = np.cos(2 * np.pi * doy / 365.25)
    new_cols["dow_sin"] = np.sin(2 * np.pi * dow / 7.0)
    new_cols["dow_cos"] = np.cos(2 * np.pi * dow / 7.0)

    # 3. Circular wind direction encoding (current)
    if "wind_direction_10m" in out.columns:
        wrad = np.deg2rad(out["wind_direction_10m"])
        wind_sin = np.sin(wrad)
        wind_cos = np.cos(wrad)
        new_cols["wind_dir_sin"] = wind_sin
        new_cols["wind_dir_cos"] = wind_cos
        if "wind_speed_10m" in out.columns:
            # U (zonal, east-west) and V (meridional, north-south) wind components
            new_cols["wind_u"] = -out["wind_speed_10m"] * wind_sin
            new_cols["wind_v"] = -out["wind_speed_10m"] * wind_cos

    # 4. Meteorological & air quality domain features
    if "temperature_2m" in out.columns and "dew_point_2m" in out.columns:
        new_cols["dew_point_depression"] = out["temperature_2m"] - out["dew_point_2m"]
    if "apparent_temperature" in out.columns and "temperature_2m" in out.columns:
        new_cols["heat_index_delta"] = out["apparent_temperature"] - out["temperature_2m"]
    if "wind_gusts_10m" in out.columns and "wind_speed_10m" in out.columns:
        new_cols["gust_factor"] = out["wind_gusts_10m"] - out["wind_speed_10m"]
    if "pm2_5" in out.columns and "pm10" in out.columns:
        new_cols["pm_ratio"] = out["pm2_5"] / (out["pm10"].clip(lower=1.0))

    # Rain binary indicator at current hour
    if "precipitation" in out.columns:
        new_cols["is_raining"] = (out["precipitation"] > 0.05).astype(np.int8)

    # 5. Lags, rate-of-change (diffs), and rolling statistics
    for col in CORE_LAG_COLS:
        if col not in out.columns:
            continue
        s = out[col]
        for lag in LAG_STEPS:
            # Avoid exploding feature count on secondary vars
            if col in ["dew_point_2m", "pm10", "cloud_cover", "shortwave_radiation"] and lag not in [1, 6, 24]:
                continue
            new_cols[f"{col}_lag_{lag}h"] = s.shift(lag)

        for d in DIFF_STEPS:
            if col in ["dew_point_2m", "pm10", "cloud_cover", "shortwave_radiation"] and d not in [3, 24]:
                continue
            new_cols[f"{col}_diff_{d}h"] = s - s.shift(d)

        for win in ROLL_WINDOWS:
            if col in ["dew_point_2m", "pm10", "cloud_cover", "shortwave_radiation"] and win not in [24]:
                continue
            min_p = max(1, win // 2)
            new_cols[f"{col}_roll_mean_{win}h"] = s.rolling(win, min_periods=min_p).mean()
            if col in ["us_aqi", "temperature_2m", "relative_humidity_2m", "wind_speed_10m", "pressure_msl", "precipitation"]:
                new_cols[f"{col}_roll_std_{win}h"] = s.rolling(win, min_periods=min_p).std().fillna(0.0)
            if col in ["precipitation", "uv_index", "us_aqi", "wind_speed_10m"] and win == 24:
                new_cols[f"{col}_roll_max_{win}h"] = s.rolling(win, min_periods=min_p).max()
            if col == "precipitation" and win in [6, 24]:
                new_cols[f"{col}_roll_sum_{win}h"] = s.rolling(win, min_periods=1).sum()

    # Wind direction lags (circular)
    if "wind_dir_sin" in new_cols and "wind_dir_cos" in new_cols:
        wsin_s = pd.Series(new_cols["wind_dir_sin"], index=out.index)
        wcos_s = pd.Series(new_cols["wind_dir_cos"], index=out.index)
        for lag in [1, 3, 6, 24]:
            new_cols[f"wind_dir_sin_lag_{lag}h"] = wsin_s.shift(lag)
            new_cols[f"wind_dir_cos_lag_{lag}h"] = wcos_s.shift(lag)
        new_cols["wind_dir_sin_roll_mean_24h"] = wsin_s.rolling(24, min_periods=6).mean()
        new_cols["wind_dir_cos_roll_mean_24h"] = wcos_s.rolling(24, min_periods=6).mean()

    # Concatenate all new columns at once to avoid DataFrame fragmentation
    feat_df = pd.concat([out, pd.DataFrame(new_cols, index=out.index)], axis=1)

    # 6. 24h-ahead targets (shift(-horizon)); newest 24h remain NaN for forecasting only
    if include_targets:
        target_cols = {}
        for t in DIRECT_TARGETS:
            if t in feat_df.columns:
                target_cols[f"target_{t}"] = feat_df[t].shift(-horizon)
        if "wind_direction_10m" in feat_df.columns:
            target_cols["target_wind_direction_10m"] = feat_df["wind_direction_10m"].shift(-horizon)
        target_cols["target_timestamp"] = feat_df["timestamp"] + pd.Timedelta(hours=horizon)
        feat_df = pd.concat([feat_df, pd.DataFrame(target_cols, index=feat_df.index)], axis=1)

    return feat_df


def get_model_feature_columns(df: pd.DataFrame) -> List[str]:
    """Return sorted list of numeric, leak-free modeling feature columns."""
    exclude_prefixes = ("target_",)
    exclude_exact = {
        "timestamp",
        "location",
        "latitude",
        "longitude",
        "aqi_source",
        "season",
    }
    feature_cols = []
    for col in df.columns:
        if col in exclude_exact or col.startswith(exclude_prefixes):
            continue
        if col.endswith("_invalid") or col.endswith("_was_missing") or col.endswith("_missing"):
            continue
        if pd.api.types.is_numeric_dtype(df[col]):
            feature_cols.append(col)
    return feature_cols


def build_feature_matrix_cli() -> None:
    """Quick CLI wrapper matching project conventions."""
    from src.pipelines.backfill import run_backfill

    run_backfill()


if __name__ == "__main__":
    build_feature_matrix_cli()
