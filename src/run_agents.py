"""CLI entrypoint for running the AgentWeather LangGraph cycle."""

from __future__ import annotations

import argparse
import logging

from src.agents.graph import execute_agent_cycle

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")


def main() -> None:
    parser = argparse.ArgumentParser(description="Execute AgentWeather LangGraph reasoning cycle.")
    parser.add_argument("--mode", choices=["hourly", "daily", "manual"], default="hourly")
    parser.add_argument("--force-report", action="store_true", help="Always execute Weather Report Agent.")
    parser.add_argument("--no-hopsworks", action="store_true", help="Skip syncing logs to Hopsworks.")
    parser.add_argument("--trigger-retrain", action="store_true", help="Spawn local training subprocess if drift fires.")
    args = parser.parse_args()

    state = execute_agent_cycle(
        run_mode=args.mode,
        force_report=args.force_report,
        sync_hopsworks=not args.no_hopsworks,
        trigger_retrain_subprocess=args.trigger_retrain,
    )

    print("\n=== AGENTWEATHER RUN SUMMARY ===")
    print("Run ID:", state["run_id"])
    print("Trace:")
    for step in state.get("execution_trace", []):
        print("  -", step)
    print("Forecasts (+24h):", state.get("forecasts", {}))
    print("Alerts triggered:", len(state.get("alerts", [])))
    print("Drift detected:", state.get("drift_detected", False))
    print("Weather report generated:", state.get("weather_report_executed", False))


if __name__ == "__main__":
    main()
