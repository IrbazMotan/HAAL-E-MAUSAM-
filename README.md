# AgentWeather (Haal-e-Mausam)

**Agentic Multi-Metric Weather & AQI Forecasting System — Karachi, Pakistan**  
*10Pearls SHINE Internship Cohort 10 (2026)*

- **Live Dashboard (Streamlit Community Cloud):** [https://haal-e-mausam.streamlit.app](https://haal-e-mausam.streamlit.app)
- **Technical Report:** [REPORT.md](REPORT.md)
- **GitHub Repository:** [https://github.com/IrbazMotan/HAAL-E-MAUSAM-](https://github.com/IrbazMotan/HAAL-E-MAUSAM-)
- **Automated CI/CD:** [.github/workflows/hourly_ingest.yml](.github/workflows/hourly_ingest.yml) · [.github/workflows/daily_training.yml](.github/workflows/daily_training.yml)

AgentWeather predicts **six core weather and air-quality metrics 24 hours ahead** using a multi-family ML pipeline, a Hopsworks-backed Feature Store & Model Registry (with local Parquet mirror), a **LangGraph 4-agent reasoning layer**, GitHub Actions CI/CD automation, SHAP explainability, and a broadcast-style **Streamlit dashboard**.

---

## Forecasted Metrics (+24h Horizon)

| Metric | Target Key(s) | Unit |
| :--- | :--- | :--- |
| **Air Quality Index** | `us_aqi` | US AQI |
| **Temperature (2m)** | `temperature_2m` | °C |
| **Precipitation & Rain Probability** | `precipitation`, `precipitation_probability` | mm, % |
| **Relative Humidity (2m)** | `relative_humidity_2m` | % |
| **UV Index** | `uv_index` | UV |
| **Wind (10m)** | `wind_speed_10m`, `wind_dir_sin`, `wind_dir_cos` → `wind_direction_10m` | km/h, ° |

*(Wind direction uses circular `(sin, cos)` decomposition during training and is reconstructed via `atan2` to `[0°, 360°)`.)*

---

## Architecture Overview

```text
Open-Meteo Weather / Forecast / Air Quality APIs (+ optional live AQICN)
       │
       ▼
[1] Data & Feature Pipeline  (src/pipelines/backfill.py, src/pipelines/ingest.py)
       ├─ Multi-source fusion, physical range checks, documented imputation
       └─ 241 time, cyclical, lag, diff, rolling & meteorological domain features
       │
       ▼
[2] Feature Store & Model Registry  (src/storage/feature_store.py)
       ├─ Primary: Hopsworks Free Tier (HAAL_E_MAUSAM)
       └─ Resilient local mirror: data/store/*.parquet & models/registry/
       │
       ▼
[3] Multi-Family Training Pipeline  (src/pipelines/train.py)
       ├─ Baseline: Naive 24h Persistence (`naive_24h`)
       ├─ Statistical: SARIMAX (`sarimax`)
       ├─ Classical ML: Random Forest (`random_forest`)
       ├─ Deep Learning: PyTorch 2-layer LSTM (`lstm`)
       └─ Champion gate: promotes ONLY if validation RMSE improves
       │
       ▼
[4] LangGraph Agentic Reasoning Layer  (src/agents/graph.py)
       START -> forecast_agent -> alert_agent -> drift_agent -> [daily / new alert] -> weather_report_agent -> END
       ├─ Forecast Ledger (`forecast_ledger`)
       ├─ Agent Call Log & Failure Log (`agent_call_log`)
       ├─ Drift Log (`drift_log`: Data Drift PSI/KS + Model Drift RMSE ratio)
       └─ Alerts & Broadcast Reports (`alerts_log`, `weather_reports`)
       │
       ▼
[5] Streamlit Broadcast Dashboard  (app.py)
```

---

## Repository Layout

```text
├── .github/workflows/
│   ├── hourly_ingest.yml       # Hourly live ingestion + LangGraph cycle
│   └── daily_training.yml      # Daily + drift-triggered retraining, EDA & SHAP
├── .streamlit/config.toml      # Dashboard theme & server config
├── app.py                      # Streamlit broadcast dashboard
├── REPORT.md                   # Final technical report (sources, imputation, metrics, agents)
├── requirements.txt            # Full Python dependencies (PyTorch optional for LSTM)
├── src/
│   ├── config.py               # Central paths, thresholds, sources & credentials
│   ├── run_agents.py           # CLI entrypoint for LangGraph agent cycle
│   ├── storage/feature_store.py
│   ├── features/
│   │   ├── pipeline_utils.py   # Shared fusion, validation & imputation (no train/serve skew)
│   │   └── build_lag_features.py
│   ├── pipelines/
│   │   ├── backfill.py         # Historical CSV -> feature store backfill
│   │   ├── ingest.py           # Hourly live API ingestion
│   │   └── train.py            # Multi-family training & champion/challenger registry
│   ├── agents/
│   │   ├── state.py            # Shared AgentWeatherState schema
│   │   ├── alert_rules.py      # Deterministic hazard rules for all 6 metrics
│   │   ├── drift.py            # Data Drift (PSI, KS) + Model Drift (RMSE ratio)
│   │   ├── llm_client.py       # Groq LLM wrapper with retry, logging & fallback
│   │   └── graph.py            # Single compiled LangGraph StateGraph
│   └── analysis/
│       ├── eda.py              # Summary JSON + 5 high-resolution EDA charts
│       └── explain.py          # SHAP global drivers, bar & beeswarm plots
└── tests/
    └── test_agentweather.py    # Unit & integration tests
```

---

## Quickstart (Local)

1. **Create & activate environment**
   ```bash
   python -m venv venv
   # Windows PowerShell:
   .\venv\Scripts\Activate.ps1
   ```
2. **Install dependencies** (skip `torch` for a lightweight CPU setup)
   ```bash
   pip install -r requirements.txt
   # Or without PyTorch:
   # grep -v '^torch' requirements.txt > req_cpu.txt && pip install -r req_cpu.txt
   ```
3. **Configure environment**
   Copy `.env.example` to `.env` and fill in optional credentials:
   - `HOPSWORKS_API_KEY` — Hopsworks Feature Store & Model Registry sync
   - `GROQ_API_KEY` — Groq LLM API for natural-language alerts & news reports (deterministic fallbacks run automatically when omitted)
   - `AQICN_TOKEN` — optional secondary live AQI station fusion
4. **Run the pipeline end-to-end**
   ```bash
   python -m src.pipelines.backfill --no-hopsworks
   python -m src.analysis.eda
   python -m src.pipelines.train --no-hopsworks --skip-lstm
   python -m src.analysis.explain
   python -m src.run_agents --mode daily --force-report --no-hopsworks
   ```
   *(Drop `--no-hopsworks` to sync directly to Hopsworks, and drop `--skip-lstm` when PyTorch is installed.)*
5. **Run tests**
   ```bash
   pytest -v
   ```
6. **Launch the Streamlit dashboard**
   ```bash
   streamlit run app.py
   ```

---

## GitHub Actions Secrets (for Automated CI/CD)

Configure under **Repository Settings → Secrets and variables → Actions**:
- `HOPSWORKS_API_KEY` (optional; enables Hopsworks sync)
- `HOPSWORKS_PROJECT` (defaults to `HAAL_E_MAUSAM`)
- `GROQ_API_KEY` (optional; enables Groq LLM alerts & reports)
- `GROQ_MODEL` (defaults to `llama-3.3-70b-versatile`)
- `AQICN_TOKEN` (optional; enables live AQICN fusion)

Workflows:
- **`hourly_ingest.yml`**: runs at minute `5` of every hour UTC (`5 * * * *`) to ingest fresh data and execute the LangGraph cycle.
- **`daily_training.yml`**: runs daily at `01:00 UTC` (`0 1 * * *`) and supports `workflow_dispatch` (used by the Drift Agent to trigger extra retraining).

---

## Free-Tier Deployment (Streamlit Community Cloud)

1. Push this repository (including `models/registry/`, `artifacts/`, and `data/store/` mirror files) to GitHub.
2. On [share.streamlit.io](https://share.streamlit.io), create an app pointing to `app.py`.
3. Note: Keep `torch` commented out in `requirements.txt` if you encounter free-tier memory/install limits (the dashboard loads pre-trained artifacts and does not require PyTorch for classical/statistical champions).
