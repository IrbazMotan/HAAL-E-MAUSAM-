"""Thorough Exploratory Data Analysis (EDA) for all 6 AgentWeather metrics (Karachi).

Generates:
- `artifacts/eda/eda_summary.json`: summary statistics, skewness, kurtosis, IQR outliers,
  missingness before imputation, diurnal peaks, seasonal averages, correlation matrix,
  and precipitation class imbalance.
- High-resolution PNG charts under `artifacts/eda/` for the dashboard and final report:
  1. `distributions_overview.png` — histograms + KDE for all 6 metrics
  2. `diurnal_seasonal_profiles.png` — mean hourly cycle by Karachi season
  3. `correlation_heatmap.png` — Pearson correlation across core weather & AQI features
  4. `monthly_trends.png` — monthly time-series evolution (2022–2026)
  5. `wind_rose_karachi.png` — polar wind direction & speed distribution (sea breeze signature!)
"""

from __future__ import annotations

import json
import logging
from typing import Dict

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from src.config import DISPLAY_TARGETS, EDA_DIR, METRICS_META, TIMEZONE
from src.storage.feature_store import FeatureStoreClient

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")
logger = logging.getLogger("agentweather.eda")

SEASON_MAP = {0: "Winter", 1: "Spring", 2: "Monsoon", 3: "Autumn"}


def run_eda() -> Dict:
    """Compute comprehensive EDA across all 6 metrics and save summary + charts."""
    store = FeatureStoreClient()
    df = store.load_features()
    if df.empty:
        raise RuntimeError("Feature store is empty. Run `python -m src.pipelines.backfill` first.")

    df["local_ts"] = pd.to_datetime(df["timestamp"], utc=True).dt.tz_convert(TIMEZONE)
    df["season_name"] = df["season_code"].map(SEASON_MAP)

    sns.set_theme(style="whitegrid", palette="deep")
    metrics_summary: Dict[str, Dict] = {}

    for col in DISPLAY_TARGETS:
        s = df[col].dropna()
        q1, q3 = float(s.quantile(0.25)), float(s.quantile(0.75))
        iqr = q3 - q1
        lo_fence, hi_fence = q1 - 1.5 * iqr, q3 + 1.5 * iqr
        outliers = int(((s < lo_fence) | (s > hi_fence)).sum())

        miss_flag = f"{col}_was_missing"
        raw_missing_pct = float(df[miss_flag].mean() * 100) if miss_flag in df.columns else float(df[col].isna().mean() * 100)

        diurnal = df.groupby("hour")[col].mean()
        seasonal = df.groupby("season_name")[col].mean().round(2).to_dict()

        metrics_summary[col] = {
            "display_name": METRICS_META[col]["display_name"],
            "unit": METRICS_META[col]["unit"],
            "count_non_null": int(len(s)),
            "raw_missing_pct": round(raw_missing_pct, 2),
            "mean": round(float(s.mean()), 3),
            "std": round(float(s.std()), 3),
            "min": round(float(s.min()), 3),
            "p25": round(q1, 3),
            "median": round(float(s.median()), 3),
            "p75": round(q3, 3),
            "p95": round(float(s.quantile(0.95)), 3),
            "max": round(float(s.max()), 3),
            "skewness": round(float(s.skew()), 3),
            "kurtosis": round(float(s.kurtosis()), 3),
            "iqr_outlier_count": outliers,
            "iqr_outlier_pct": round(outliers / max(len(s), 1) * 100, 2),
            "peak_hour_pkt": int(diurnal.idxmax()),
            "trough_hour_pkt": int(diurnal.idxmin()),
            "seasonal_mean": seasonal,
        }

    # Extra insights for precipitation & AQI hazards
    rain_hours = int((df["precipitation"] > 0.05).sum())
    aqi_unhealthy = int((df["us_aqi"] > 100).sum())
    aqi_very_unhealthy = int((df["us_aqi"] > 200).sum())
    extreme_uv = int((df["uv_index"] >= 6).sum())

    corr_cols = [
        "us_aqi",
        "pm2_5",
        "pm10",
        "temperature_2m",
        "relative_humidity_2m",
        "dew_point_2m",
        "precipitation",
        "precipitation_probability",
        "uv_index",
        "wind_speed_10m",
        "pressure_msl",
        "cloud_cover",
    ]
    corr_cols = [c for c in corr_cols if c in df.columns]
    corr_matrix = df[corr_cols].corr().round(3)

    # ---- Chart 1: Distributions Overview ----
    fig, axes = plt.subplots(2, 4, figsize=(18, 8))
    fig.suptitle("AgentWeather Karachi — Distribution of All Target Metrics (2022–2026)", fontsize=15, fontweight="bold")
    for ax, col in zip(axes.ravel(), DISPLAY_TARGETS):
        s = df[col].dropna()
        sns.histplot(s, bins=35, kde=(col != "precipitation"), ax=ax, color="#0B6E99", alpha=0.75)
        ax.set_title(f"{METRICS_META[col]['short_name']} ({METRICS_META[col]['unit']})", fontweight="bold")
        ax.set_xlabel("")
        if col == "precipitation":
            ax.set_yscale("log")
            ax.set_ylabel("Count (log)")
    plt.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(EDA_DIR / "distributions_overview.png", dpi=140)
    plt.close(fig)

    # ---- Chart 2: Diurnal Cycle by Karachi Season ----
    plot_cols = ["us_aqi", "temperature_2m", "relative_humidity_2m", "uv_index", "wind_speed_10m", "precipitation_probability"]
    fig, axes = plt.subplots(2, 3, figsize=(16, 8.5))
    fig.suptitle("Diurnal Cycle (PKT) by Karachi Season", fontsize=15, fontweight="bold")
    season_order = ["Winter", "Spring", "Monsoon", "Autumn"]
    palette = {"Winter": "#2B6CB0", "Spring": "#DD6B20", "Monsoon": "#0D9488", "Autumn": "#9F7AEA"}
    for ax, col in zip(axes.ravel(), plot_cols):
        grp = df.groupby(["season_name", "hour"], observed=True)[col].mean().reset_index()
        for season in season_order:
            sub = grp[grp["season_name"] == season]
            if not sub.empty:
                ax.plot(sub["hour"], sub[col], label=season, linewidth=2.1, color=palette[season])
        ax.set_title(f"{METRICS_META[col]['display_name']}", fontweight="bold")
        ax.set_xlabel("Hour of Day (PKT)")
        ax.set_ylabel(METRICS_META[col]["unit"])
        ax.set_xticks(range(0, 24, 3))
        ax.legend(fontsize=8)
    plt.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(EDA_DIR / "diurnal_seasonal_profiles.png", dpi=140)
    plt.close(fig)

    # ---- Chart 3: Correlation Heatmap ----
    fig, ax = plt.subplots(figsize=(11, 8.5))
    mask = np.triu(np.ones_like(corr_matrix, dtype=bool))
    sns.heatmap(
        corr_matrix,
        mask=mask,
        annot=True,
        fmt=".2f",
        cmap="RdBu_r",
        vmin=-1,
        vmax=1,
        center=0,
        linewidths=0.5,
        ax=ax,
    )
    ax.set_title("Karachi Weather & Air Quality Correlation Matrix", fontsize=14, fontweight="bold")
    plt.tight_layout()
    fig.savefig(EDA_DIR / "correlation_heatmap.png", dpi=140)
    plt.close(fig)

    # ---- Chart 4: Monthly Trends ----
    monthly = df.set_index("local_ts")[["us_aqi", "temperature_2m", "relative_humidity_2m", "wind_speed_10m", "uv_index", "precipitation"]].resample("MS").agg(
        {"us_aqi": "mean", "temperature_2m": "mean", "relative_humidity_2m": "mean", "wind_speed_10m": "mean", "uv_index": "mean", "precipitation": "sum"}
    )
    fig, axes = plt.subplots(3, 2, figsize=(15, 9.5), sharex=True)
    fig.suptitle("Monthly Trends in Karachi (2022–2026)", fontsize=15, fontweight="bold")
    colors = ["#E53E3E", "#DD6B20", "#2B6CB0", "#0D9488", "#D69E2E", "#3182CE"]
    for ax, col, c in zip(axes.ravel(), monthly.columns, colors):
        ax.plot(monthly.index, monthly[col], color=c, linewidth=2)
        ax.fill_between(monthly.index, monthly[col], alpha=0.12, color=c)
        lbl = "Monthly Total (mm)" if col == "precipitation" else f"Mean ({METRICS_META[col]['unit']})"
        ax.set_title(METRICS_META[col]["display_name"], fontweight="bold")
        ax.set_ylabel(lbl)
    plt.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(EDA_DIR / "monthly_trends.png", dpi=140)
    plt.close(fig)

    # ---- Chart 5: Polar Wind Rose ----
    fig = plt.figure(figsize=(8, 7))
    ax = fig.add_subplot(111, projection="polar")
    wdir_rad = np.deg2rad(df["wind_direction_10m"].dropna())
    bins = np.linspace(0, 2 * np.pi, 17)
    counts, _ = np.histogram(wdir_rad, bins=bins)
    centers = (bins[:-1] + bins[1:]) / 2
    width = (2 * np.pi) / 16 * 0.9
    ax.bar(centers, counts / len(wdir_rad) * 100, width=width, color="#0B6E99", alpha=0.8, edgecolor="white")
    ax.set_theta_zero_location("N")
    ax.set_theta_direction(-1)
    ax.set_title("Karachi Wind Direction Frequency (%)\nPrevailing SW Arabian Sea Breeze", fontsize=13, fontweight="bold", pad=18)
    fig.savefig(EDA_DIR / "wind_rose_karachi.png", dpi=140, bbox_inches="tight")
    plt.close(fig)

    summary = {
        "total_rows": int(len(df)),
        "date_start": str(df["timestamp"].min()),
        "date_end": str(df["timestamp"].max()),
        "metrics": metrics_summary,
        "highlights": {
            "rain_hours_gt_0_05mm": rain_hours,
            "rain_hour_pct": round(rain_hours / len(df) * 100, 2),
            "aqi_unhealthy_sensitive_hours_gt_100": aqi_unhealthy,
            "aqi_very_unhealthy_hours_gt_200": aqi_very_unhealthy,
            "high_uv_hours_ge_6": extreme_uv,
            "precip_prob_available_from": str(df.loc[df["precipitation_probability"].notna(), "timestamp"].min()),
        },
        "correlation_matrix": corr_matrix.to_dict(),
    }

    out_json = EDA_DIR / "eda_summary.json"
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    logger.info("EDA complete! Summary saved to %s and 5 charts saved to %s.", out_json, EDA_DIR)
    return summary


if __name__ == "__main__":
    run_eda()
