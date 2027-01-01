# AgentWeather (Haal-e-Mausam) — Technical Report

**City:** Karachi, Pakistan (`24.8607°N, 67.0011°E`, `Asia/Karachi` / PKT)  
**Horizon:** 24 hours ahead (`t + 24h`) across 6 weather & air-quality metrics  
**Live Dashboard:** [https://haal-e-mausam.streamlit.app](https://haal-e-mausam.streamlit.app)  
**Repository:** [https://github.com/IrbazMotan/HAAL-E-MAUSAM-](https://github.com/IrbazMotan/HAAL-E-MAUSAM-)  
**Program:** 10Pearls SHINE Internship Cohort 10 (2026)

---

## 1. Data Sources & Multi-Source Fusion

| Source | Endpoint / File | Variables | Coverage |
| :--- | :--- | :--- | :--- |
| **Open-Meteo Weather Archive** | `archive-api.open-meteo.com/v1/archive` (`karachi_weather_2021-11_to_2026-11.csv`) | Temp, humidity, dew point, apparent temp, precip, rain, pressure, cloud cover, wind speed/dir/gusts, solar radiation, `is_day` | Historical backfill (trimmed to AQI start) |
| **Open-Meteo Historical Forecast Archive** | `historical-forecast-api.open-meteo.com/v1/forecast` (`karachi_forecast_archive.csv`) | `uv_index`, `precipitation_probability`, overlapping weather vars | `precipitation_probability` available from `2024-04-25 09:00 UTC` |
| **Open-Meteo Air Quality (CAMS Global)** | `air-quality-api.open-meteo.com/v1/air-quality` (`karachi_air_quality_2022-08_to_2026-11.csv`) | `us_aqi`, `european_aqi`, `pm2_5`, `pm10` | `2022-08-05 00:00 UTC` → `2026-11-30 18:00 UTC` |
| **AQICN (WAQI, optional live)** | `api.waqi.info/feed/geo:{lat};{lon}/` | Live station `us_aqi`, `pm2_5`, `pm10` | Blended 50/50 on matching hour when `AQICN_TOKEN` is set |

**Fusion Strategy (`src/features/pipeline_utils.py`):**
- All timestamps are localized to `Asia/Karachi` if naive, converted to UTC, deduplicated, and reindexed onto a contiguous hourly grid.
- For overlapping continuous variables (`temperature_2m`, `relative_humidity_2m`, `precipitation`, `wind_speed_10m`), weighted fusion (`0.6 × archive + 0.4 × forecast`) is applied when both sources exist, while retaining `temp_source_diff` as a disagreement feature.
- Circular `wind_direction_10m` uses source priority (archive primary, forecast fallback) to prevent invalid linear averaging near `0°/360°`.
- Both historical backfill (`src/pipelines/backfill.py`) and hourly live ingestion (`src/pipelines/ingest.py`) share the exact same fusion, validation, imputation, and feature-engineering modules to eliminate training–serving skew.

---

## 2. Missing-Value Imputation & Feature Engineering

### Documented Imputation Strategy
1. **Physical range validation:** Out-of-bounds values are replaced with `NaN` and flagged (`<col>_invalid`). Zero invalid values were caught in the backfill dataset.
2. **Pre-imputation missingness flags:** `<col>_was_missing` is recorded before filling any gap.
3. **Continuous variables:** Time interpolation (`limit=6h`, inside) → forward-fill (`limit=6h`) → seasonal diurnal median (`month`, `hour`).
4. **Precipitation (`precipitation`, `rain`):** Conservative dry default (`0.0 mm`) so storms are never fabricated.
5. **Rain probability (`precipitation_probability`):** Short-gap interpolation (`limit=3h`) only — **6 short gaps imputed**, while long pre-`2024-04-25` gaps remain `NaN` so training uses only real observed probabilities (`22,724` target rows vs. `37,867` for all other targets).
6. **Wind direction:** Interpolated in `(sin, cos)` unit-circle space and reconstructed via `atan2`.

### Feature Matrix Summary (`artifacts/backfill_summary.json`)
- **Total rows:** `37,891` hourly records (`2022-08-05` to `2026-11-30`)
- **Engineered features:** `241` leak-free numeric modeling features (`296` total columns including targets & flags)
  - Local PKT calendar features (`hour`, `day`, `day_of_week`, `month`, `year`, `day_of_year`, `week_of_year`, `is_weekend`, `season_code`)
  - Cyclical encodings (`sin`/`cos` of `hour`, `day_of_year`, `day_of_week`, `wind_direction_10m`) and `(u, v)` wind components
  - Domain features (`dew_point_depression`, `heat_index_delta`, `gust_factor`, `pm_ratio`, `is_raining`)
  - Lags (`1, 2, 3, 6, 12, 24, 48, 72h`), diffs (`1, 3, 6, 24h`), and rolling stats (`6, 24, 72h` mean/std/max/sum)
- **Forecast-only tail:** Newest `24` rows have `NaN` targets and are reserved strictly for live forecasting.

---

## 3. EDA Highlights (`artifacts/eda/eda_summary.json`)

- **Air Quality (`us_aqi`):** Mean `92.0`, median `83.0`, max `300.0`. Winter (`111.7`) and Autumn (`101.9`) show the worst pollution; Monsoon sea breeze clears air (`79.7`). `10,026` hours exceeded AQI `100` and `272` exceeded `200`. Peak hour: `19:00 PKT`.
- **Temperature (`temperature_2m`):** Mean `26.6°C`, range `8.9–41.6°C`, peaking at `14:00 PKT` (Monsoon mean `29.2°C`, Winter `20.9°C`).
- **Precipitation & Rain Probability:** Strongly zero-inflated (arid climate) — only `2,472` hours (`6.52%`) had rain `> 0.05 mm`, heavily concentrated in Monsoon.
- **Relative Humidity:** Mean `66.6%` (`77.7%` in Monsoon vs. `52.2%` in Winter), peaking at `06:00 PKT`.
- **UV Index:** Mean `1.70`, peak `7.85` at `13:00 PKT`, with `3,463` high-UV (`>= 6`) hours.
- **Wind:** Mean `14.1 km/h`, peaking at `16:00 PKT`, dominated by the prevailing SW Arabian Sea breeze (`220–271°` median/Q3).

Five charts are generated under `artifacts/eda/` (`distributions_overview.png`, `diurnal_seasonal_profiles.png`, `correlation_heatmap.png`, `monthly_trends.png`, `wind_rose_karachi.png`).

---

## 4. Multi-Family Modeling & Evaluation Results

Models were evaluated using a **chronological 70% / 15% / 15% split** with **24-hour embargo gaps** to prevent leakage across boundaries (`train=26,456`, `val=5,645`, `test=5,646`; for `precipitation_probability`: `train=15,822`, `val=3,367`, `test=3,367`).

**One model per family (+ required naive baseline):**
- **Baseline:** `naive_24h` (persistence `y(t)`)
- **Statistical:** `sarimax` (`SARIMAX(1,0,1)` with exogenous diurnal/lag regressors)
- **Classical ML:** `random_forest` (scikit-learn `RandomForestRegressor` with median imputation)
- **Deep Learning:** `lstm` (PyTorch 2-layer sequence-to-one LSTM, 24h input window, `torch-2.16.0+cpu`)

### Promoted Champion Models (Selected by Lowest Validation RMSE)

| Target | Champion (`v1`) | Family | Val RMSE | Naive Val RMSE | Test RMSE | Test MAE | Test R² |
| :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: |
| `us_aqi` | `lstm` | Deep Learning | **15.9298** | 19.1952 | 11.2946 | 7.7709 | **0.6555** |
| `temperature_2m` | `random_forest` | Classical ML | **1.3579** | 1.3657 | 0.9773 | 0.6660 | **0.9404** |
| `precipitation` | `lstm` | Deep Learning | **0.3779** | 0.5354 | 0.0620 | 0.0277 | -0.5214 |
| `precipitation_probability` | `lstm` | Deep Learning | **10.1886** | 13.4852 | 5.4029 | 2.1021 | 0.1044 |
| `relative_humidity_2m` | `lstm` | Deep Learning | **12.9835** | 13.4906 | 9.6164 | 6.5377 | **0.7623** |
| `uv_index` | `lstm` | Deep Learning | **0.3431** | 0.4155 | 0.4296 | 0.1845 | **0.9687** |
| `wind_speed_10m` | `random_forest` | Classical ML | **3.3267** | 3.7751 | 2.8148 | 2.1912 | **0.6082** |
| `wind_dir_sin` | `lstm` | Deep Learning | **0.4933** | 0.5509 | 0.3461 | 0.2312 | **0.5558** |
| `wind_dir_cos` | `lstm` | Deep Learning | **0.3924** | 0.4604 | 0.3158 | 0.2378 | **0.6770** |

Every promoted champion strictly outperformed the `naive_24h` persistence baseline on validation RMSE (**Deep Learning `lstm`** won 7/9 targets; **Classical ML `random_forest`** won 2/9 targets).

---

## 5. SHAP Explainability (`artifacts/shap/`)

Using `shap.TreeExplainer` over the 800 most recent hours (champion LightGBM or LightGBM surrogate for non-LightGBM champions):

| Target | Top Driver (`mean |SHAP|`) | 2nd Driver | 3rd Driver |
| :--- | :--- | :--- | :--- |
| `us_aqi` | `pm2_5` (5.605) | `us_aqi` (4.058) | `pm2_5_roll_mean_6h` (2.450) |
| `temperature_2m` | `temperature_2m` (2.174) | `temperature_2m_lag_24h` (0.312) | `temperature_2m_lag_48h` (0.270) |
| `precipitation` | `pressure_msl_roll_mean_72h` (0.004) | `precipitation_roll_std_72h` (0.004) | `day_of_year` (0.002) |
| `precipitation_probability` | `precipitation_probability` (1.061) | `cloud_cover_roll_mean_24h` (0.517) | `precipitation_probability_lag_1h` (0.318) |
| `relative_humidity_2m` | `dew_point_depression` (8.459) | `relative_humidity_2m` (7.615) | `temperature_2m_lag_12h` (1.170) |
| `uv_index` | `uv_index` (0.862) | `shortwave_radiation` (0.432) | `uv_index_lag_72h` (0.234) |
| `wind_speed_10m` | `wind_speed_10m` (2.958) | `wind_speed_10m_lag_1h` (0.911) | `precipitation_probability_roll_mean_72h` (0.435) |

---

### Latest Live Champion Registry (Includes Automated `v2` / `v3` Promotions)

| Target | Champion | Family | Version | Val RMSE | Test RMSE | Test R² |
| :--- | :--- | :--- | :---: | ---: | ---: | ---: |
| `us_aqi` | `lightgbm` | Classical ML | v1 | 14.8303 | 9.3191 | 0.6613 |
| `temperature_2m` | `lightgbm` | Classical ML | v1 | 1.2603 | 0.8503 | 0.9110 |
| `precipitation` | `lstm` | Deep Learning | **v3** | 0.3744 | 0.0496 | 0.0291 |
| `precipitation_probability` | `lstm` | Deep Learning | v1 | 9.2806 | 7.4205 | -0.1108 |
| `relative_humidity_2m` | `lightgbm` | Classical ML | **v3** | 12.3122 | 9.6766 | 0.7293 |
| `uv_index` | `lstm` | Deep Learning | **v2** | 0.3402 | 0.4459 | 0.9670 |
| `wind_speed_10m` | `lightgbm` | Classical ML | **v3** | 3.3080 | 2.6952 | 0.6418 |
| `wind_dir_sin` | `lstm` | Deep Learning | **v2** | 0.4936 | 0.3308 | 0.5322 |
| `wind_dir_cos` | `lightgbm` | Classical ML | **v3** | 0.3879 | 0.2972 | 0.7030 |

## 6. Agentic Reasoning Layer & Live Production Performance

All four agents execute inside a single compiled LangGraph `StateGraph` (`src/agents/graph.py`):
`START → forecast_agent → alert_agent → drift_agent → [conditional] → weather_report_agent → END`

**Cumulative live production snapshot (`run_20261227_233920_90984`, feature store updated through `2026-12-27 23:00 UTC`):**
- **Feature Store:** **`38,544`** hourly rows (`2022-08-05` → `2026-12-27 23:00 UTC`).
- **Forecast Agent:** **`240`** forecasts logged across **`30`** automated runs (`forecast_ledger.parquet`).
- **Alert Agent:** Deterministic rules across all 6 metrics fired **`13`** alerts (`alerts_log.parquet`), with tailored guidance for the general public, sensitive groups, and outdoor workers.
- **Drift Agent:** **`691`** total drift checks logged (`600` `data_drift` + **`91` `model_drift`**, `478` flagged across seasonal shifts and validation-ratio monitoring).
- **Weather Report Agent & LLM Call / Failure Log:** **`32`** total LLM calls logged — **`25` `success`**, **`4` `fallback`** (pre-key runs), and **`3` `error`** (2× initial `llama-3.1-8b-instant` 404 before switching to `openai/gpt-oss-120b` / `openai/gpt-oss-20b`, 1× empty completion fallback). Every non-success call is explicitly preserved in `agent_call_log.parquet` and surfaced in the dashboard's **Drift & Logs → Failure / Fallback Log** tab.

---

## 7. Issues Encountered & Fixes Applied

1. **Corrupted stale `pip-24.0.dist-info/entry_points.txt` in OneDrive venv:** Caused `OSError: [Errno 22]` during `pytest` and `sklearn` (`narwhals`) entry-point discovery. Fixed by removing the stale `pip-24.0.dist-info` folder (leaving `pip-26.3.dist-info` intact).
2. **`SARIMAX` `res.params` indexing error:** `statsmodels` returned a `numpy.ndarray` without `.index`, causing SARIMAX fits to be skipped on the first run. Fixed in `src/pipelines/train.py` with safe `hasattr(params, "index")` handling and `np.nan_to_num`.
3. **Zero-inflated `precipitation_probability` history:** Open-Meteo only began archiving `precipitation_probability` on `2024-04-25`. Preserving pre-2024-04 rows as `NaN` prevented fabricating synthetic training labels.
4. **Offline / missing Groq key resilience:** Verified end-to-end deterministic fallback templates and structured failure logging so hourly runs never crash on API downtime or missing credentials.
5. **Hopsworks Model Registry `Models` dataset missing:** Online login succeeded (`HAAL_E_MAUSAM` / `haal_e_mausam_featurestore`), but `get_model_registry()` failed because the Serving/Models dataset is not enabled in the Hopsworks UI. Updated `src/storage/feature_store.py` to degrade gracefully so Feature Store syncing still works while keeping models in the local registry until Serving is enabled.

---

## 8. Verification

- **Unit, integration & acceptance tests:** `pytest tests -v` — **17/17 passed** (`tests/test_acceptance.py`: 9/9 `TC01–TC10`, `tests/test_agentweather.py`: 8/8 unit & integration tests).
- **CI/CD automation:** `.github/workflows/hourly_ingest.yml` (hourly ingestion + agents) and `.github/workflows/daily_training.yml` (daily & drift-triggered retraining + EDA/SHAP + report).
