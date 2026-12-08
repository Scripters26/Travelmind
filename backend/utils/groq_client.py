"""
Async Groq client using Groq's OpenAI-compatible Chat Completions endpoint.
Supports strict json_schema mode on supported models and json_object fallback,
with 429 rate-limit backoff and 15s request timeout.
"""

import asyncio
import json
import logging
import os
from typing import Any, Dict, Optional, Type

import httpx
from pydantic import BaseModel, ValidationError

from config.pipeline_config import (
    GROQ_FALLBACK_MODEL,
    GROQ_MAX_OUTPUT_TOKENS,
    GROQ_RESEARCH_FALLBACK_MODEL,
    GROQ_RESEARCH_MODEL,
    GROQ_RESEARCH_TEMPERATURE,
    GROQ_RESEARCH_TIMEOUT_SECONDS,
    GROQ_STRICT_SCHEMA_MODELS,
    GROQ_SYNTHESIS_MODEL,
    GROQ_SYNTHESIS_TEMPERATURE,
    GROQ_TIMEOUT_SECONDS,
    STAGE1_RESEARCH_SYSTEM_PROMPT,
)
from utils.gemini_client import _load_env_once

logger = logging.getLogger("travelmind.groq")

GROQ_CHAT_URL = "https://api.groq.com/openai/v1/chat/completions"


def _get_groq_api_key() -> str:
    _load_env_once()
    api_key = (os.getenv("GROQ_API_KEY") or "").strip()
    if not api_key:
        raise RuntimeError("GROQ_API_KEY is not set")
    return api_key


def _make_strict_json_schema(schema: Dict[str, Any]) -> Dict[str, Any]:
    """Ensure additionalProperties: false on object schemas for Groq strict mode."""
    if not isinstance(schema, dict):
        return schema
    out = dict(schema)
    if out.get("type") == "object":
        out.setdefault("additionalProperties", False)
    if "properties" in out and isinstance(out["properties"], dict):
        out["properties"] = {
            k: _make_strict_json_schema(v) for k, v in out["properties"].items()
        }
    if "items" in out and isinstance(out["items"], dict):
        out["items"] = _make_strict_json_schema(out["items"])
    if "$defs" in out and isinstance(out["$defs"], dict):
        out["$defs"] = {
            k: _make_strict_json_schema(v) for k, v in out["$defs"].items()
        }
    return out


async def _post_groq_chat(
    *,
    model: str,
    messages: list[Dict[str, str]],
    response_format: Dict[str, Any],
    timeout_seconds: int = GROQ_TIMEOUT_SECONDS,
    temperature: float = GROQ_SYNTHESIS_TEMPERATURE,
    max_tokens: int = GROQ_MAX_OUTPUT_TOKENS,
) -> str:
    api_key = _get_groq_api_key()
    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
    }
    payload = {
        "model": model,
        "messages": messages,
        "temperature": temperature,
        "max_tokens": max_tokens,
        "response_format": response_format,
    }

    last_error: Optional[Exception] = None
    for attempt in range(3):
        try:
            async with httpx.AsyncClient(timeout=timeout_seconds) as client:
                resp = await client.post(GROQ_CHAT_URL, headers=headers, json=payload)

            if resp.status_code == 429:
                retry_after = float(resp.headers.get("retry-after", 1.5 * (attempt + 1)))
                logger.warning(
                    "Stage 2 (Groq) rate limited (429) on %s; retrying in %.1fs",
                    model,
                    retry_after,
                )
                await asyncio.sleep(min(retry_after, 6.0))
                continue

            if resp.status_code >= 500:
                logger.warning(
                    "Stage 2 (Groq) server error %s on %s; attempt %d/3",
                    resp.status_code,
                    model,
                    attempt + 1,
                )
                await asyncio.sleep(1.0 * (attempt + 1))
                continue

            resp.raise_for_status()
            data = resp.json()
            return data["choices"][0]["message"]["content"]

        except (httpx.TimeoutException, httpx.HTTPError, KeyError, IndexError) as exc:
            last_error = exc
            if attempt < 2:
                await asyncio.sleep(0.8 * (attempt + 1))
                continue
            raise RuntimeError(f"Stage 2 (Groq) failed on {model}: {exc}") from exc

    raise RuntimeError(f"Stage 2 (Groq) failed on {model} after retries: {last_error}")


async def synthesize_structured_json(
    *,
    system_prompt: str,
    user_prompt: str,
    schema_model: Optional[Type[BaseModel]] = None,
    schema_name: str = "travel_desk_output",
) -> Dict[str, Any]:
    """
    Call Groq to synthesize structured JSON, validate with Pydantic if provided,
    and retry once with the validation error appended if validation fails.
    """
    models_to_try = [GROQ_SYNTHESIS_MODEL, GROQ_FALLBACK_MODEL]
    last_error: Optional[Exception] = None

    for model in models_to_try:
        use_strict = schema_model is not None and model in GROQ_STRICT_SCHEMA_MODELS
        if use_strict and schema_model is not None:
            raw_schema = _make_strict_json_schema(schema_model.model_json_schema())
            response_format: Dict[str, Any] = {
                "type": "json_schema",
                "json_schema": {
                    "name": schema_name,
                    "strict": False,
                    "schema": raw_schema,
                },
            }
        else:
            response_format = {"type": "json_object"}

        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ]

        try:
            raw_text = await _post_groq_chat(
                model=model,
                messages=messages,
                response_format=response_format,
            )
            parsed = json.loads(raw_text)

            if schema_model is not None:
                try:
                    validated = schema_model.model_validate(parsed)
                    return validated.model_dump()
                except ValidationError as val_err:
                    logger.warning(
                        "Stage 2 (Groq) validation failed on %s, retrying once: %s",
                        model,
                        val_err,
                    )
                    retry_messages = messages + [
                        {"role": "assistant", "content": raw_text},
                        {
                            "role": "user",
                            "content": (
                                "Your previous JSON failed schema validation with this error:\n"
                                f"{val_err}\n\n"
                                "Fix ONLY the invalid/missing fields and return valid JSON."
                            ),
                        },
                    ]
                    retry_text = await _post_groq_chat(
                        model=model,
                        messages=retry_messages,
                        response_format=response_format,
                    )
                    retry_parsed = json.loads(retry_text)
                    validated = schema_model.model_validate(retry_parsed)
                    return validated.model_dump()

            return parsed

        except Exception as exc:
            last_error = exc
            logger.error("Stage 2 (Groq) error with model %s: %s", model, exc)
            continue

    raise RuntimeError(f"Stage 2 (Groq) synthesis failed: {last_error}")


async def research_with_groq(
    *,
    desk_name: str,
    research_prompt: str,
    timeout_seconds: int = GROQ_RESEARCH_TIMEOUT_SECONDS,
) -> tuple[str, list[Dict[str, str]], float]:
    """
    Stage 1: Gather live web research using Groq Compound (built-in web search).
    Returns (raw_research_text, sources, duration_seconds).
    """
    import time

    t0 = time.perf_counter()
    api_key = _get_groq_api_key()
    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
    }
    models_to_try = [GROQ_RESEARCH_MODEL, GROQ_RESEARCH_FALLBACK_MODEL]
    last_error: Optional[Exception] = None

    for model in models_to_try:
        payload = {
            "model": model,
            "messages": [
                {"role": "system", "content": STAGE1_RESEARCH_SYSTEM_PROMPT},
                {"role": "user", "content": research_prompt},
            ],
            "temperature": GROQ_RESEARCH_TEMPERATURE,
            "max_tokens": GROQ_MAX_OUTPUT_TOKENS,
        }
        for attempt in range(2):
            try:
                async with httpx.AsyncClient(timeout=timeout_seconds) as client:
                    resp = await client.post(GROQ_CHAT_URL, headers=headers, json=payload)

                if resp.status_code == 429:
                    retry_after = float(resp.headers.get("retry-after", 2.0 * (attempt + 1)))
                    logger.warning(
                        "[%s] Stage 1 (Groq %s) rate limited (429); retrying in %.1fs",
                        desk_name,
                        model,
                        retry_after,
                    )
                    await asyncio.sleep(min(retry_after, 6.0))
                    continue

                resp.raise_for_status()
                data = resp.json()
                message = data["choices"][0]["message"]
                raw_text = (message.get("content") or "").strip()

                sources: list[Dict[str, str]] = []
                seen_urls: set[str] = set()
                for tool_call in message.get("executed_tools") or []:
                    search_results = (tool_call.get("search_results") or {}).get("results") or []
                    for item in search_results:
                        url = item.get("url") or ""
                        title = item.get("title") or url
                        if url and url not in seen_urls:
                            seen_urls.add(url)
                            sources.append({"title": title, "url": url})

                elapsed = time.perf_counter() - t0
                logger.info(
                    "[%s] Stage 1 (Groq %s) completed in %.2fs (%d chars, %d sources)",
                    desk_name,
                    model,
                    elapsed,
                    len(raw_text),
                    len(sources),
                )
                return raw_text, sources, elapsed

            except Exception as exc:
                last_error = exc
                logger.warning("[%s] Stage 1 (Groq %s) error: %s", desk_name, model, str(exc)[:200])
                if attempt == 0:
                    await asyncio.sleep(1.0)
                    continue
                break

    elapsed = time.perf_counter() - t0
    raise RuntimeError(f"[{desk_name}] Stage 1 (Groq Compound) failed after {elapsed:.2f}s: {last_error}")
