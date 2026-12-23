"""Groq LLM Client Wrapper with Retry, Latency Tracking, Logging & Deterministic Fallback.

Every single LLM invocation produces a structured log entry saved in the Agent Call Log:
`call_id, run_id, timestamp, agent_name, prompt, response, model_used, latency_ms, status, error_message`.
Any call with `status != 'success'` automatically populates the Failure Log on the dashboard.
"""

from __future__ import annotations

import logging
import time
import uuid
from datetime import datetime, timezone
from typing import Any, Callable, Dict, Tuple

from src.config import GROQ_API_KEY, GROQ_FALLBACK_MODEL, GROQ_MODEL

logger = logging.getLogger("agentweather.llm")


def invoke_groq_with_fallback(
    run_id: str,
    agent_name: str,
    system_prompt: str,
    user_prompt: str,
    fallback_fn: Callable[[], str],
    temperature: float = 0.3,
    max_tokens: int = 550,
) -> Tuple[str, Dict[str, Any]]:
    """Call Groq chat completions API with primary -> secondary model -> deterministic fallback.

    Returns `(response_text, call_log_record)`.
    """
    call_id = f"{run_id}_{agent_name}_{uuid.uuid4().hex[:8]}"
    started = time.perf_counter()
    timestamp = datetime.now(timezone.utc).isoformat()
    full_prompt = f"[SYSTEM]\n{system_prompt}\n\n[USER]\n{user_prompt}"

    if not GROQ_API_KEY:
        fallback_text = fallback_fn()
        latency_ms = round((time.perf_counter() - started) * 1000, 2)
        log = {
            "call_id": call_id,
            "run_id": run_id,
            "timestamp": timestamp,
            "agent_name": agent_name,
            "prompt": full_prompt[:4000],
            "response": fallback_text[:4000],
            "model_used": "deterministic_fallback",
            "latency_ms": latency_ms,
            "status": "fallback",
            "error_message": "GROQ_API_KEY not configured; used rule-based fallback template.",
        }
        return fallback_text, log

    last_error = ""
    try:
        from groq import Groq

        client = Groq(api_key=GROQ_API_KEY)
        for model_name in [GROQ_MODEL, GROQ_FALLBACK_MODEL]:
            try:
                t0 = time.perf_counter()
                completion = client.chat.completions.create(
                    model=model_name,
                    messages=[
                        {"role": "system", "content": system_prompt},
                        {"role": "user", "content": user_prompt},
                    ],
                    temperature=temperature,
                    max_tokens=max_tokens,
                )
                text = (completion.choices[0].message.content or "").strip()
                if not text:
                    raise ValueError("Empty response from Groq completion.")
                latency_ms = round((time.perf_counter() - t0) * 1000, 2)
                log = {
                    "call_id": call_id,
                    "run_id": run_id,
                    "timestamp": timestamp,
                    "agent_name": agent_name,
                    "prompt": full_prompt[:4000],
                    "response": text[:4000],
                    "model_used": model_name,
                    "latency_ms": latency_ms,
                    "status": "success",
                    "error_message": "",
                }
                return text, log
            except Exception as exc:
                last_error = f"{model_name}: {exc}"
                logger.warning("Groq call failed on %s (%s); trying fallback...", model_name, exc)
    except Exception as exc:
        last_error = f"groq_init: {exc}"
        logger.warning("Groq client error: %s", exc)

    # All LLM attempts failed -> deterministic fallback
    fallback_text = fallback_fn()
    latency_ms = round((time.perf_counter() - started) * 1000, 2)
    log = {
        "call_id": call_id,
        "run_id": run_id,
        "timestamp": timestamp,
        "agent_name": agent_name,
        "prompt": full_prompt[:4000],
        "response": fallback_text[:4000],
        "model_used": "deterministic_fallback",
        "latency_ms": latency_ms,
        "status": "error",
        "error_message": last_error[:1000],
    }
    return fallback_text, log
