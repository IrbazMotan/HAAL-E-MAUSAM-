"""Shared multi-source fusion, physical validation, and documented imputation utilities.

Used identically by BOTH historical backfill (`src/pipelines/backfill.py`) and
hourly live ingestion (`src/pipelines/ingest.py`) to eliminate training-serving skew.
"""

from __future__ import annotations

from typing import Dict, Optional, Tuple

import numpy as np
import pandas as pd

from src.config import CITY_NAME, LATITUDE, LONGITUDE, TIMEZONE, VALID_RANGES


def standardize_timestamps(series: pd.Series, source_tz: Optional[str] = TIMEZONE) -> pd.Series:
    """Parse timestamps and convert to UTC-aware hourly timestamps."""
    ts = pd.to_datetime(series, errors="coerce")
    if ts.dt.tz is None:
        ts = ts.dt.tz_localize(source_tz or "UTC", ambiguous="NaT", nonexistent="NaT")
    return ts.dt.tz_convert("UTC")


def validate_physical_ranges(df: pd.DataFrame) -> Tuple[pd.DataFrame, Dict[str, int]]:
    """Coerce numeric columns, flag physically impossible values, and replace them with NaN."""
    out = df.copy()
    invalid_counts: Dict[str, int] = {}

    for col, (lo, hi) in VALID_RANGES.items():
        if col not in out.columns:
            continue
        out[col] = pd.to_numeric(out[col], errors="coerce")
        invalid = pd.Series(False, index=out.index)
        if lo is not None:
            invalid |= out[col] < lo
        if hi is not None:
            invalid |= out[col] > hi
        cnt = int(invalid.sum())
        if cnt:
            invalid_counts[col] = cnt
            out.loc[invalid, col] = np.nan
        out[f"{col}_invalid"] = invalid.astype(np.int8)

    return out, invalid_counts


def fuse_weather_and_forecast_sources(
    weather_df: pd.DataFrame,
    forecast_df: Optional[pd.DataFrame],
    aqi_df: Optional[pd.DataFrame],
    aqicn_obs: Optional[Dict] = None,
) -> pd.DataFrame:
    """Fuse and time-align multiple data sources into one record per hourly UTC timestamp.

    Fusion strategy (documented in REPORT.md):
    1. Weather Archive (Open-Meteo ERA5/archive) vs Historical Forecast API:
       - For overlapping continuous vars (`temperature_2m`, `relative_humidity_2m`,
         `precipitation`, `wind_speed_10m`), use **source priority with weighted average**:
         if both exist, take 0.6 * archive + 0.4 * forecast; if only one exists, use it.
       - For circular `wind_direction_10m`, use **source priority** (archive primary, forecast fallback)
         to avoid invalid linear averaging around 0°/360°.
       - `uv_index` and `precipitation_probability` come exclusively from Forecast API.
       - Preserve source-disagreement feature (`temp_source_diff`) when both sources are present.
    2. Air Quality (Open-Meteo CAMS Global) + optional live AQICN station observation:
       - Primary: Open-Meteo `us_aqi`, `european_aqi`, `pm2_5`, `pm10`.
       - When live AQICN reading matches the latest hour, average `us_aqi` (50/50) and record
         `aqi_source='fused_openmeteo_aqicn'`.
    """
    w = weather_df.copy()
    w["timestamp"] = standardize_timestamps(w["timestamp"])
    w = w.dropna(subset=["timestamp"]).drop_duplicates(subset=["timestamp"], keep="last")
    w = w.set_index("timestamp").sort_index()

    # Create complete continuous hourly index across weather coverage
    full_idx = pd.date_range(start=w.index.min().floor("h"), end=w.index.max().floor("h"), freq="h", tz="UTC")
    w = w.reindex(full_idx)
    w.index.name = "timestamp"
    w["weather_source_present"] = w["temperature_2m"].notna().astype(np.int8)

    if forecast_df is not None and not forecast_df.empty:
        f = forecast_df.copy()
        tcol = "timestamp" if "timestamp" in f.columns else "time"
        f["timestamp"] = standardize_timestamps(f[tcol])
        f = f.dropna(subset=["timestamp"]).drop_duplicates(subset=["timestamp"], keep="last")
        f = f.set_index("timestamp").sort_index()
        f = f.reindex(full_idx)

        # Preserve UV & precipitation probability
        for col in ["uv_index", "precipitation_probability"]:
            if col in f.columns:
                w[col] = pd.to_numeric(f[col], errors="coerce")

        # Keep source difference before fusing
        if "temperature_2m" in f.columns:
            w["temp_source_diff"] = (w["temperature_2m"] - pd.to_numeric(f["temperature_2m"], errors="coerce")).fillna(0.0)
        else:
            w["temp_source_diff"] = 0.0

        # Weighted average fusion for overlapping continuous meteorological vars
        for col in ["temperature_2m", "relative_humidity_2m", "precipitation", "wind_speed_10m"]:
            if col in f.columns:
                f_vals = pd.to_numeric(f[col], errors="coerce")
                w_vals = pd.to_numeric(w[col], errors="coerce") if col in w.columns else pd.Series(np.nan, index=full_idx)
                both = w_vals.notna() & f_vals.notna()
                fused = w_vals.copy()
                fused.loc[both] = 0.6 * w_vals.loc[both] + 0.4 * f_vals.loc[both]
                fused.loc[w_vals.isna() & f_vals.notna()] = f_vals.loc[w_vals.isna() & f_vals.notna()]
                w[col] = fused

        # Circular source priority for wind direction
        if "wind_direction_10m" in f.columns:
            f_dir = pd.to_numeric(f["wind_direction_10m"], errors="coerce")
            w["wind_direction_10m"] = w["wind_direction_10m"].fillna(f_dir)

        w["forecast_source_present"] = f["uv_index"].notna().astype(np.int8) if "uv_index" in f.columns else 0
    else:
        w["temp_source_diff"] = 0.0
        w["forecast_source_present"] = 0
        if "uv_index" not in w.columns:
            w["uv_index"] = np.nan
        if "precipitation_probability" not in w.columns:
            w["precipitation_probability"] = np.nan

    if aqi_df is not None and not aqi_df.empty:
        a = aqi_df.copy()
        tcol = "timestamp" if "timestamp" in a.columns else "time"
        a["timestamp"] = standardize_timestamps(a[tcol])
        a = a.dropna(subset=["timestamp"]).drop_duplicates(subset=["timestamp"], keep="last")
        a = a.set_index("timestamp").sort_index()
        a = a.reindex(full_idx)
        for col in ["us_aqi", "european_aqi", "pm2_5", "pm10"]:
            if col in a.columns:
                w[col] = pd.to_numeric(a[col], errors="coerce")
        w["aqi_source_present"] = w["us_aqi"].notna().astype(np.int8) if "us_aqi" in w.columns else 0
    else:
        for col in ["us_aqi", "european_aqi", "pm2_5", "pm10"]:
            if col not in w.columns:
                w[col] = np.nan
        w["aqi_source_present"] = 0

    w["aqi_source"] = "open_meteo_cams"

    # Optional live AQICN fusion on the matching latest hour
    if aqicn_obs and aqicn_obs.get("us_aqi") is not None:
        obs_ts = pd.to_datetime(aqicn_obs["timestamp"], utc=True).floor("h")
        if obs_ts in w.index:
            live_aqi = float(aqicn_obs["us_aqi"])
            existing = w.loc[obs_ts, "us_aqi"]
            if pd.notna(existing):
                w.loc[obs_ts, "us_aqi"] = 0.5 * float(existing) + 0.5 * live_aqi
                w.loc[obs_ts, "aqi_source"] = "fused_openmeteo_aqicn"
            else:
                w.loc[obs_ts, "us_aqi"] = live_aqi
                w.loc[obs_ts, "aqi_source"] = "aqicn_only"
            for key in ["pm2_5", "pm10"]:
                if aqicn_obs.get(key) is not None and pd.isna(w.loc[obs_ts, key]):
                    w.loc[obs_ts, key] = float(aqicn_obs[key])

    w["location"] = CITY_NAME
    w["latitude"] = LATITUDE
    w["longitude"] = LONGITUDE

    return w.reset_index()


def impute_missing_values(df: pd.DataFrame) -> Tuple[pd.DataFrame, Dict[str, int]]:
    """Apply documented missing-value imputation strategy while recording missingness flags.

    Imputation rules:
    1. Record `<col>_was_missing` indicator BEFORE imputation for every core variable.
    2. Continuous weather & pollutant variables (`temperature_2m`, `relative_humidity_2m`,
       `dew_point_2m`, `apparent_temperature`, `pressure_msl`, `surface_pressure`,
       `cloud_cover`, `wind_speed_10m`, `wind_gusts_10m`, `shortwave_radiation`,
       `uv_index`, `us_aqi`, `european_aqi`, `pm2_5`, `pm10`):
       - Step A: Time interpolation for short gaps (`limit=6` hours, inside).
       - Step B: Forward-fill up to `limit=6` hours (for live-edge API hiccups).
       - Step C: Seasonal diurnal median (`month`, `hour`) fallback computed from available data.
    3. Discrete/intermittent precipitation (`precipitation`, `rain`):
       - Short gaps filled with 0.0 mm (conservative dry default — never interpolates fake storms).
    4. `precipitation_probability`:
       - Short gaps (`limit=3` hours) forward/time-interpolated ONLY.
       - Long historical gaps (before 2024-04-25 when Open-Meteo began archiving it) are left
         as NaN on the target column so training uses genuine observed probabilities only!
    5. Circular `wind_direction_10m`:
       - Interpolate in `(sin, cos)` unit-circle space (`limit=6` hours), then reconstruct via `atan2`.
    """
    out = df.copy().sort_values("timestamp").reset_index(drop=True)
    out = out.set_index("timestamp")

    imputed_counts: Dict[str, int] = {}

    # Compute local (month, hour) for seasonal-diurnal median fallback
    local_ts = out.index.tz_convert(TIMEZONE)
    month_hour = pd.MultiIndex.from_arrays([local_ts.month, local_ts.hour], names=["m", "h"])

    continuous_cols = [
        "temperature_2m",
        "relative_humidity_2m",
        "dew_point_2m",
        "apparent_temperature",
        "pressure_msl",
        "surface_pressure",
        "cloud_cover",
        "wind_speed_10m",
        "wind_gusts_10m",
        "shortwave_radiation",
        "uv_index",
        "us_aqi",
        "european_aqi",
        "pm2_5",
        "pm10",
    ]

    for col in continuous_cols:
        if col not in out.columns:
            continue
        before_na = int(out[col].isna().sum())
        out[f"{col}_was_missing"] = out[col].isna().astype(np.int8)
        if before_na > 0:
            s = out[col].interpolate(method="time", limit=6, limit_area="inside")
            s = s.ffill(limit=6)
            if s.isna().any():
                grp_med = s.groupby([local_ts.month, local_ts.hour]).transform("median")
                s = s.fillna(grp_med)
            if s.isna().any():
                s = s.fillna(s.median())
            out[col] = s
            imputed_counts[col] = before_na - int(out[col].isna().sum())

    # Precipitation: dry default (0.0) rather than fabricating rainfall via interpolation
    for col in ["precipitation", "rain"]:
        if col not in out.columns:
            continue
        before_na = int(out[col].isna().sum())
        out[f"{col}_was_missing"] = out[col].isna().astype(np.int8)
        if before_na > 0:
            out[col] = out[col].fillna(0.0)
            imputed_counts[col] = before_na

    # Precipitation probability: short-gap interpolation only (keep pre-2024-04 NaN intact!)
    if "precipitation_probability" in out.columns:
        before_na = int(out["precipitation_probability"].isna().sum())
        out["precipitation_probability_was_missing"] = out["precipitation_probability"].isna().astype(np.int8)
        if before_na > 0:
            s = out["precipitation_probability"].interpolate(method="time", limit=3, limit_area="inside")
            s = s.ffill(limit=3)
            out["precipitation_probability"] = s.clip(0.0, 100.0)
            imputed_counts["precipitation_probability"] = before_na - int(out["precipitation_probability"].isna().sum())

    # Circular wind direction interpolation in (sin, cos) space
    if "wind_direction_10m" in out.columns:
        before_na = int(out["wind_direction_10m"].isna().sum())
        out["wind_direction_10m_was_missing"] = out["wind_direction_10m"].isna().astype(np.int8)
        if before_na > 0:
            rad = np.deg2rad(out["wind_direction_10m"])
            wsin = np.sin(rad).interpolate(method="time", limit=6, limit_area="inside").ffill(limit=6)
            wcos = np.cos(rad).interpolate(method="time", limit=6, limit_area="inside").ffill(limit=6)
            # Seasonal diurnal median fallback in vector space
            if wsin.isna().any():
                wsin = wsin.fillna(wsin.groupby([local_ts.month, local_ts.hour]).transform("median")).fillna(0.0)
                wcos = wcos.fillna(wcos.groupby([local_ts.month, local_ts.hour]).transform("median")).fillna(1.0)
            angle = np.rad2deg(np.arctan2(wsin, wcos)) % 360.0
            out["wind_direction_10m"] = angle
            imputed_counts["wind_direction_10m"] = before_na - int(out["wind_direction_10m"].isna().sum())

    # Restore metadata flags
    if "is_day" in out.columns:
        is_day_fallback = ((local_ts.hour >= 6) & (local_ts.hour < 18)).astype(float)
        out["is_day"] = out["is_day"].fillna(pd.Series(is_day_fallback, index=out.index)).astype(np.int8)

    del month_hour
    return out.reset_index(), imputed_counts
