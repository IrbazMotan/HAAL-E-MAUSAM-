"""Deterministic Hazard Alert Rules across ALL 6 AgentWeather metrics (Karachi).

Rules trigger before invoking the LLM Alert Agent, guaranteeing reliable,
auditable hazard detection even if the LLM API is unavailable or rate-limited.
"""

from __future__ import annotations

from typing import Any, Dict, List


def degrees_to_compass(deg: float) -> str:
    """Convert meteorological azimuth degrees [0, 360) to 16-point compass label."""
    dirs = ["N", "NNE", "NE", "ENE", "E", "ESE", "SE", "SSE", "S", "SSW", "SW", "WSW", "W", "WNW", "NW", "NNW"]
    idx = int(((deg % 360.0) + 11.25) // 22.5) % 16
    return dirs[idx]


def evaluate_hazard_rules(forecasts: Dict[str, float]) -> List[Dict[str, Any]]:
    """Evaluate fixed meteorological & EPA/WHO hazard thresholds across all 6 metrics.

    Returns a list of triggered alert rule dicts sorted by severity.
    """
    triggered: List[Dict[str, Any]] = []

    def _add(metric: str, code: str, severity: str, title: str, value: float, unit: str, threshold: str) -> None:
        triggered.append({
            "metric": metric,
            "code": code,
            "severity": severity,  # "watch" | "warning" | "critical"
            "title": title,
            "forecast_value": round(float(value), 2),
            "unit": unit,
            "threshold": threshold,
        })

    # 1. Air Quality Index (EPA US AQI)
    aqi = forecasts.get("us_aqi")
    if aqi is not None:
        if aqi >= 301:
            _add("us_aqi", "AQI_HAZARDOUS", "critical", "Hazardous Air Quality Emergency", aqi, "AQI", ">= 301")
        elif aqi >= 201:
            _add("us_aqi", "AQI_VERY_UNHEALTHY", "critical", "Very Unhealthy Air Quality", aqi, "AQI", ">= 201")
        elif aqi >= 151:
            _add("us_aqi", "AQI_UNHEALTHY", "warning", "Unhealthy Air Quality", aqi, "AQI", ">= 151")
        elif aqi >= 101:
            _add("us_aqi", "AQI_SENSITIVE", "watch", "Unhealthy Air Quality for Sensitive Groups", aqi, "AQI", ">= 101")

    # 2. Temperature (Karachi Heat / Cold Stress)
    temp = forecasts.get("temperature_2m")
    if temp is not None:
        if temp >= 40.0:
            _add("temperature_2m", "EXTREME_HEAT", "critical", "Extreme Heatwave Alert", temp, "°C", ">= 40°C")
        elif temp >= 36.0:
            _add("temperature_2m", "HIGH_HEAT", "warning", "High Heat Advisory", temp, "°C", ">= 36°C")
        elif temp <= 10.0:
            _add("temperature_2m", "COLD_WAVE", "warning", "Cold Weather Advisory", temp, "°C", "<= 10°C")

    # 3. Precipitation & Rain Probability
    precip = forecasts.get("precipitation")
    prob = forecasts.get("precipitation_probability")
    if precip is not None:
        if precip >= 15.0:
            _add("precipitation", "SEVERE_RAIN", "critical", "Heavy Rain & Urban Flooding Risk", precip, "mm", ">= 15 mm/h")
        elif precip >= 5.0:
            _add("precipitation", "MODERATE_RAIN", "warning", "Heavy Rainfall Advisory", precip, "mm", ">= 5 mm/h")
        elif precip >= 1.0:
            _add("precipitation", "LIGHT_RAIN", "watch", "Rain Shower Watch", precip, "mm", ">= 1 mm/h")
    if prob is not None and (precip is None or precip < 5.0):
        if prob >= 75.0:
            _add("precipitation_probability", "HIGH_RAIN_PROB", "warning", "High Chance of Rainfall", prob, "%", ">= 75%")
        elif prob >= 50.0:
            _add("precipitation_probability", "MOD_RAIN_PROB", "watch", "Elevated Rain Probability", prob, "%", ">= 50%")

    # 4. Relative Humidity (Heat-Index / Discomfort & Aridity)
    hum = forecasts.get("relative_humidity_2m")
    if hum is not None:
        if hum >= 90.0:
            _add("relative_humidity_2m", "EXTREME_HUMIDITY", "warning", "Extreme Humidity & Oppressive Muggy Conditions", hum, "%", ">= 90%")
        elif hum >= 82.0 and (temp or 0) >= 30.0:
            _add("relative_humidity_2m", "HIGH_HUMID_HEAT", "watch", "High Humidity Heat Discomfort", hum, "%", ">= 82% & T >= 30°C")
        elif hum <= 15.0:
            _add("relative_humidity_2m", "VERY_LOW_HUMIDITY", "watch", "Very Dry Air & Dust/Dehydration Risk", hum, "%", "<= 15%")

    # 5. UV Index (WHO Scale)
    uv = forecasts.get("uv_index")
    if uv is not None:
        if uv >= 11.0:
            _add("uv_index", "UV_EXTREME", "critical", "Extreme UV Radiation Alert", uv, "UV", ">= 11")
        elif uv >= 8.0:
            _add("uv_index", "UV_VERY_HIGH", "warning", "Very High UV Radiation Advisory", uv, "UV", ">= 8")
        elif uv >= 6.0:
            _add("uv_index", "UV_HIGH", "watch", "High UV Exposure Watch", uv, "UV", ">= 6")

    # 6. Wind Speed (and direction context)
    wind = forecasts.get("wind_speed_10m")
    wdir = forecasts.get("wind_direction_10m")
    compass = f" from {degrees_to_compass(wdir)}" if wdir is not None else ""
    if wind is not None:
        if wind >= 45.0:
            _add("wind_speed_10m", "GALE_WIND", "critical", f"Severe Wind Gust Warning{compass}", wind, "km/h", ">= 45 km/h")
        elif wind >= 32.0:
            _add("wind_speed_10m", "STRONG_WIND", "warning", f"Strong Wind Advisory{compass}", wind, "km/h", ">= 32 km/h")
        elif wind >= 25.0:
            _add("wind_speed_10m", "BREEZY_WIND", "watch", f"Breezy / Gusty Conditions{compass}", wind, "km/h", ">= 25 km/h")

    sev_rank = {"critical": 0, "warning": 1, "watch": 2}
    triggered.sort(key=lambda r: sev_rank.get(r["severity"], 9))
    return triggered


def build_fallback_alert_message(rule: Dict[str, Any]) -> Dict[str, str]:
    """Deterministic, high-quality audience-segmented alert fallback when LLM is unavailable."""
    metric = rule["metric"]
    val = rule["forecast_value"]
    unit = rule["unit"]
    title = rule["title"]

    templates = {
        "us_aqi": {
            "general_public": f"{title} (forecast: {val} {unit}). Keep windows closed during peak haze hours and limit prolonged outdoor exercise.",
            "sensitive_groups": "Children, older adults, and people with asthma or heart disease should stay indoors with clean filtered air and keep rescue medication handy.",
            "outdoor_workers": "Wear a properly fitted N95/KN95 respirator outdoors, schedule heavy tasks during cleaner sea-breeze hours, and take indoor recovery breaks.",
        },
        "temperature_2m": {
            "general_public": f"{title} (forecast: {val} {unit}). Drink water regularly, wear light breathable clothing, and avoid midday sun exposure (12:00–16:00 PKT).",
            "sensitive_groups": "Infants, elderly residents, and those with cardiovascular conditions should stay in cooled spaces and monitor for dizziness or heat exhaustion.",
            "outdoor_workers": "Enforce mandatory 15-minute shaded hydration breaks every hour, use electrolyte fluids, and shift heavy labor to early morning.",
        },
        "precipitation": {
            "general_public": f"{title} (forecast: {val} {unit}). Plan extra travel time, avoid waterlogged underpasses in Karachi, and stay clear of downed power lines.",
            "sensitive_groups": "Avoid unnecessary travel during heavy downpours; elderly residents and persons with mobility challenges should remain indoors.",
            "outdoor_workers": "Suspend elevated/electrical work during active rainfall, wear waterproof high-visibility gear, and secure loose equipment.",
        },
        "precipitation_probability": {
            "general_public": f"{title} (forecast: {val} {unit}). Carry rain protection and check local road conditions before commuting.",
            "sensitive_groups": "Allow extra time for safe indoor transit and avoid damp, poorly ventilated areas if prone to respiratory flare-ups.",
            "outdoor_workers": "Keep tarps and waterproof gear ready, monitor radar updates, and move electrical tools under shelter before rain starts.",
        },
        "relative_humidity_2m": {
            "general_public": f"{title} (forecast: {val} {unit}). Sweat evaporates more slowly in humid air—hydrate frequently and keep living spaces ventilated.",
            "sensitive_groups": "Individuals with asthma or heat intolerance may experience discomfort; stay in dehumidified or air-conditioned spaces.",
            "outdoor_workers": "Expect higher heat strain than air temperature suggests; rotate tasks frequently and watch for early signs of heat cramps.",
        },
        "uv_index": {
            "general_public": f"{title} (forecast: {val} {unit}). Use SPF 30+ broad-spectrum sunscreen, UV-blocking sunglasses, and a hat during midday hours.",
            "sensitive_groups": "Fair-skinned individuals and children should seek full shade between 11:00 and 15:00 PKT and wear protective long sleeves.",
            "outdoor_workers": "Wear UPF-rated clothing, wide-brim hard-hat shades, and reapply SPF 30+ every 2 hours while working in direct sunlight.",
        },
        "wind_speed_10m": {
            "general_public": f"{title} (forecast: {val} {unit}). Secure balcony items, exercise caution while riding motorcycles, and watch for airborne dust.",
            "sensitive_groups": "High winds may kick up coastal dust and allergens; people with respiratory conditions should limit outdoor exposure.",
            "outdoor_workers": "Halt crane, scaffolding, and rooftop operations if gusts intensify; wear eye protection against blowing sand and debris.",
        },
    }

    return templates.get(
        metric,
        {
            "general_public": f"{title} (forecast: {val} {unit}). Stay alert and monitor local updates.",
            "sensitive_groups": "Take extra precautions and remain indoors if uncomfortable.",
            "outdoor_workers": "Follow site safety protocols and adjust outdoor schedules accordingly.",
        },
    )
