"""Unified Feature Store, Logging & Model Registry Client.

Primary backend: **Hopsworks Free Tier** (`HAAL_E_MAUSAM`).
Local resilient mirror: **Parquet / JSON files** under `data/store/` and `models/registry/`.

All writes ALWAYS update the local mirror so the Streamlit dashboard, tests, and offline runs
stay fast and reliable. When `HOPSWORKS_API_KEY` is configured, `USE_HOPSWORKS=true`, and the
network is reachable, writes and model registrations also sync directly to Hopsworks.
"""

from __future__ import annotations

import json
import logging
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

import pandas as pd

from src.config import (
    AGENT_CALL_LOG_PARQUET,
    AGENT_STATE_JSON,
    ALERTS_LOG_PARQUET,
    DRIFT_LOG_PARQUET,
    FEATURES_PARQUET,
    FG_AGENT_CALL_LOG,
    FG_ALERTS_LOG,
    FG_DRIFT_LOG,
    FG_FEATURES,
    FG_FORECAST_LEDGER,
    FG_RAW_OBS,
    FG_WEATHER_REPORTS,
    FORECAST_LEDGER_PARQUET,
    HOPSWORKS_API_KEY,
    HOPSWORKS_PROJECT,
    RAW_OBS_PARQUET,
    REGISTRY_DIR,
    REGISTRY_JSON,
    USE_HOPSWORKS,
    WEATHER_REPORTS_PARQUET,
)

logger = logging.getLogger("agentweather.store")


def _clean_df_for_parquet(df: pd.DataFrame) -> pd.DataFrame:
    """Normalize object/timezone dtypes so Parquet serialization never fails."""
    out = df.copy()
    for col in out.columns:
        if pd.api.types.is_datetime64_any_dtype(out[col]):
            if out[col].dt.tz is None:
                out[col] = out[col].dt.tz_localize("UTC")
            else:
                out[col] = out[col].dt.tz_convert("UTC")
    return out


class FeatureStoreClient:
    """Read/write facade over Hopsworks Feature Store + local Parquet mirror."""

    def __init__(self, use_hopsworks: Optional[bool] = None) -> None:
        self.use_hopsworks = USE_HOPSWORKS if use_hopsworks is None else use_hopsworks
        self._project = None
        self._fs = None
        self._mr = None
        self._hw_attempted = False
        self.hopsworks_connected = False

    def _connect_hopsworks(self) -> bool:
        """Lazily authenticate with Hopsworks if enabled and credentials are set."""
        if self._hw_attempted:
            return self.hopsworks_connected
        self._hw_attempted = True

        if not self.use_hopsworks or not HOPSWORKS_API_KEY:
            logger.info("Hopsworks disabled or API key missing; using local Parquet Feature Store mirror.")
            return False

        try:
            import hopsworks

            self._project = hopsworks.login(
                project=HOPSWORKS_PROJECT,
                api_key_value=HOPSWORKS_API_KEY,
                engine="python",
            )
            self._fs = self._project.get_feature_store()
            try:
                self._mr = self._project.get_model_registry()
            except Exception as mr_exc:
                self._mr = None
                logger.warning(
                    "Hopsworks Model Registry unavailable (%s); Feature Store will still sync, "
                    "models remain in local registry until Serving/Models dataset is enabled.",
                    mr_exc,
                )
            self.hopsworks_connected = True
            logger.info("Connected to Hopsworks project '%s'.", self._project.name)
            return True
        except Exception as exc:
            logger.warning("Hopsworks unavailable (%s); continuing with local Parquet store.", exc)
            self.hopsworks_connected = False
            return False

    def _sync_to_hopsworks_fg(
        self,
        df: pd.DataFrame,
        fg_name: str,
        primary_key: List[str],
        event_time: Optional[str] = None,
        description: str = "",
        version: int = 1,
    ) -> bool:
        """Best-effort upsert into a Hopsworks Feature Group."""
        if df.empty or not self._connect_hopsworks():
            return False
        try:
            fg_df = df.copy()
            # Lowercase column names for Hopsworks Hive/Iceberg compatibility
            fg_df.columns = [c.lower() for c in fg_df.columns]
            pk = [c.lower() for c in primary_key]
            et = event_time.lower() if event_time else None

            fg = self._fs.get_or_create_feature_group(
                name=fg_name,
                version=version,
                primary_key=pk,
                event_time=et,
                description=description,
                online_enabled=False,
            )
            fg.insert(fg_df, write_options={"wait_for_job": False})
            logger.info("Synced %d rows to Hopsworks FG '%s' v%d.", len(fg_df), fg_name, version)
            return True
        except Exception as exc:
            logger.warning("Failed to sync FG '%s' to Hopsworks: %s", fg_name, exc)
            return False

    def _write_local_upsert(self, df: pd.DataFrame, path: Path, dedup_keys: List[str]) -> None:
        df_clean = _clean_df_for_parquet(df)
        path.parent.mkdir(parents=True, exist_ok=True)
        if path.exists():
            existing = pd.read_parquet(path)
            existing = _clean_df_for_parquet(existing)
            combined = pd.concat([existing, df_clean], ignore_index=True)
            valid_keys = [k for k in dedup_keys if k in combined.columns]
            if valid_keys:
                combined = combined.drop_duplicates(subset=valid_keys, keep="last")
        else:
            combined = df_clean
        sort_col = dedup_keys[0] if dedup_keys and dedup_keys[0] in combined.columns else None
        if sort_col:
            combined = combined.sort_values(sort_col).reset_index(drop=True)
        combined.to_parquet(path, index=False)

    def _read_local(self, path: Path) -> pd.DataFrame:
        if not path.exists():
            return pd.DataFrame()
        return pd.read_parquet(path)

    # ------------------------------------------
    # 1. Raw Observations & Feature Matrix
    # ------------------------------------------
    def save_raw_observations(self, df: pd.DataFrame, sync_hopsworks: bool = True) -> None:
        self._write_local_upsert(df, RAW_OBS_PARQUET, ["timestamp"])
        if sync_hopsworks:
            self._sync_to_hopsworks_fg(
                df,
                FG_RAW_OBS,
                primary_key=["timestamp"],
                event_time="timestamp",
                description="Fused hourly raw weather, UV, precip prob & AQI observations for Karachi.",
            )

    def load_raw_observations(self) -> pd.DataFrame:
        return self._read_local(RAW_OBS_PARQUET)

    def save_features(self, df: pd.DataFrame, overwrite_local: bool = False, sync_hopsworks: bool = True) -> None:
        df_clean = _clean_df_for_parquet(df)
        if overwrite_local or not FEATURES_PARQUET.exists():
            df_clean.sort_values("timestamp").reset_index(drop=True).to_parquet(FEATURES_PARQUET, index=False)
        else:
            self._write_local_upsert(df_clean, FEATURES_PARQUET, ["timestamp"])
        if sync_hopsworks:
            self._sync_to_hopsworks_fg(
                df_clean,
                FG_FEATURES,
                primary_key=["timestamp"],
                event_time="timestamp",
                description="Engineered hourly features & 24h-ahead shifted targets for Karachi.",
            )

    def load_features(self) -> pd.DataFrame:
        df = self._read_local(FEATURES_PARQUET)
        if not df.empty and "timestamp" in df.columns:
            df["timestamp"] = pd.to_datetime(df["timestamp"], utc=True)
            df = df.sort_values("timestamp").reset_index(drop=True)
        return df

    # ------------------------------------------
    # 2. Forecast Ledger
    # ------------------------------------------
    def append_forecasts(self, records: List[Dict[str, Any]], sync_hopsworks: bool = True) -> None:
        if not records:
            return
        df = pd.DataFrame(records)
        for tcol in ["timestamp", "issued_at", "target_timestamp"]:
            if tcol in df.columns:
                df[tcol] = pd.to_datetime(df[tcol], utc=True)
        self._write_local_upsert(df, FORECAST_LEDGER_PARQUET, ["run_id", "metric", "target_timestamp"])
        if sync_hopsworks:
            self._sync_to_hopsworks_fg(
                df,
                FG_FORECAST_LEDGER,
                primary_key=["run_id", "metric"],
                event_time="issued_at",
                description="Every 24h-ahead forecast produced by AgentWeather Forecast Agent.",
            )

    def load_forecast_ledger(self) -> pd.DataFrame:
        df = self._read_local(FORECAST_LEDGER_PARQUET)
        if not df.empty:
            for tcol in ["timestamp", "issued_at", "target_timestamp"]:
                if tcol in df.columns:
                    df[tcol] = pd.to_datetime(df[tcol], utc=True)
        return df

    # ------------------------------------------
    # 3. Agent Call Log (and Failure Log)
    # ------------------------------------------
    def append_agent_calls(self, records: List[Dict[str, Any]], sync_hopsworks: bool = True) -> None:
        if not records:
            return
        df = pd.DataFrame(records)
        if "timestamp" in df.columns:
            df["timestamp"] = pd.to_datetime(df["timestamp"], utc=True)
        self._write_local_upsert(df, AGENT_CALL_LOG_PARQUET, ["call_id"])
        if sync_hopsworks:
            self._sync_to_hopsworks_fg(
                df,
                FG_AGENT_CALL_LOG,
                primary_key=["call_id"],
                event_time="timestamp",
                description="LLM prompt, response, latency, model and status log for every agent call.",
            )

    def load_agent_call_log(self) -> pd.DataFrame:
        df = self._read_local(AGENT_CALL_LOG_PARQUET)
        if not df.empty and "timestamp" in df.columns:
            df["timestamp"] = pd.to_datetime(df["timestamp"], utc=True)
        return df

    # ------------------------------------------
    # 4. Drift Log
    # ------------------------------------------
    def append_drift_events(self, records: List[Dict[str, Any]], sync_hopsworks: bool = True) -> None:
        if not records:
            return
        df = pd.DataFrame(records)
        if "timestamp" in df.columns:
            df["timestamp"] = pd.to_datetime(df["timestamp"], utc=True)
        self._write_local_upsert(df, DRIFT_LOG_PARQUET, ["event_id"])
        if sync_hopsworks:
            self._sync_to_hopsworks_fg(
                df,
                FG_DRIFT_LOG,
                primary_key=["event_id"],
                event_time="timestamp",
                description="Data drift and model drift events logged by Drift Agent.",
            )

    def load_drift_log(self) -> pd.DataFrame:
        df = self._read_local(DRIFT_LOG_PARQUET)
        if not df.empty and "timestamp" in df.columns:
            df["timestamp"] = pd.to_datetime(df["timestamp"], utc=True)
        return df

    # ------------------------------------------
    # 5. Alerts & Weather Reports Logs
    # ------------------------------------------
    def append_alerts(self, records: List[Dict[str, Any]], sync_hopsworks: bool = True) -> None:
        if not records:
            return
        df = pd.DataFrame(records)
        if "timestamp" in df.columns:
            df["timestamp"] = pd.to_datetime(df["timestamp"], utc=True)
        self._write_local_upsert(df, ALERTS_LOG_PARQUET, ["alert_id"])
        if sync_hopsworks:
            self._sync_to_hopsworks_fg(
                df,
                FG_ALERTS_LOG,
                primary_key=["alert_id"],
                event_time="timestamp",
                description="Hazardous weather and AQI alerts generated by Alert Agent.",
            )

    def load_alerts_log(self) -> pd.DataFrame:
        df = self._read_local(ALERTS_LOG_PARQUET)
        if not df.empty and "timestamp" in df.columns:
            df["timestamp"] = pd.to_datetime(df["timestamp"], utc=True)
        return df

    def append_weather_report(self, record: Dict[str, Any], sync_hopsworks: bool = True) -> None:
        df = pd.DataFrame([record])
        if "timestamp" in df.columns:
            df["timestamp"] = pd.to_datetime(df["timestamp"], utc=True)
        self._write_local_upsert(df, WEATHER_REPORTS_PARQUET, ["report_id"])
        if sync_hopsworks:
            self._sync_to_hopsworks_fg(
                df,
                FG_WEATHER_REPORTS,
                primary_key=["report_id"],
                event_time="timestamp",
                description="News-style weather reports written by Weather Report Agent.",
            )

    def load_weather_reports(self) -> pd.DataFrame:
        df = self._read_local(WEATHER_REPORTS_PARQUET)
        if not df.empty and "timestamp" in df.columns:
            df["timestamp"] = pd.to_datetime(df["timestamp"], utc=True)
        return df

    # ------------------------------------------
    # 6. Shared LangGraph State Snapshot
    # ------------------------------------------
    def save_agent_state(self, state: Dict[str, Any]) -> None:
        AGENT_STATE_JSON.parent.mkdir(parents=True, exist_ok=True)
        serializable = dict(state)
        serializable["saved_at"] = datetime.now(timezone.utc).isoformat()
        with open(AGENT_STATE_JSON, "w", encoding="utf-8") as f:
            json.dump(serializable, f, indent=2, default=str)

    def load_agent_state(self) -> Dict[str, Any]:
        if not AGENT_STATE_JSON.exists():
            return {}
        with open(AGENT_STATE_JSON, "r", encoding="utf-8") as f:
            return json.load(f)

    # ------------------------------------------
    # 7. Model Registry Sync
    # ------------------------------------------
    def load_registry(self) -> Dict[str, Any]:
        if not REGISTRY_JSON.exists():
            return {"updated_at": None, "models": {}}
        with open(REGISTRY_JSON, "r", encoding="utf-8") as f:
            return json.load(f)

    def save_registry(self, registry: Dict[str, Any]) -> None:
        REGISTRY_DIR.mkdir(parents=True, exist_ok=True)
        registry["updated_at"] = datetime.now(timezone.utc).isoformat()
        with open(REGISTRY_JSON, "w", encoding="utf-8") as f:
            json.dump(registry, f, indent=2, default=str)

    def register_model_hopsworks(
        self,
        model_name: str,
        model_dir: Path,
        metrics: Dict[str, float],
        description: str = "",
    ) -> Optional[int]:
        """Register promoted champion model in Hopsworks Model Registry (best-effort)."""
        if not self._connect_hopsworks() or self._mr is None:
            return None
        try:
            hw_model = self._mr.python.create_model(
                name=model_name,
                metrics={k: float(v) for k, v in metrics.items() if isinstance(v, (int, float))},
                description=description,
            )
            hw_model.save(str(model_dir))
            logger.info("Registered '%s' v%s in Hopsworks Model Registry.", model_name, hw_model.version)
            return int(hw_model.version)
        except Exception as exc:
            logger.warning("Failed to register model '%s' in Hopsworks: %s", model_name, exc)
            return None
