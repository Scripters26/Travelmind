"""
Two-stage AI pipeline utilities:
  Stage 1: Research (Gemini with Google Search grounding, plain-text output)
  Stage 2: Synthesis (Groq with structured JSON output + Pydantic validation)
"""

import asyncio
import logging
import time
from typing import Any, Dict, List, Optional, Tuple, Type

from google.genai import types
from pydantic import BaseModel

from config.pipeline_config import (
    GEMINI_FALLBACK_MODEL,
    GEMINI_MAX_OUTPUT_TOKENS,
    GEMINI_RESEARCH_MODEL,
    GEMINI_RESEARCH_TEMPERATURE,
    GEMINI_TIMEOUT_SECONDS,
    MAX_RESEARCH_CHARS_PER_DESK,
    STAGE1_RESEARCH_SYSTEM_PROMPT,
    STAGE2_SYNTHESIS_SYSTEM_PROMPT,
)
from utils.gemini_client import get_genai_client
from utils.groq_client import research_with_groq, synthesize_structured_json

logger = logging.getLogger("travelmind.llm")

SUPPORTED_GEMMA_MODELS = [
    GEMINI_RESEARCH_MODEL,
    GEMINI_FALLBACK_MODEL,
]

RETRYABLE_MODEL_ERRORS = (
    "429",
    "500",
    "503",
    "504",
    "RESOURCE_EXHAUSTED",
    "INTERNAL",
    "UNAVAILABLE",
    "InternalServerError",
    "HTTP 500",
    "status_code=500",
    "status code: 500",
)


def is_retryable_model_error(error: str) -> bool:
    return any(marker in error for marker in RETRYABLE_MODEL_ERRORS)


def _extract_grounding_sources(response: Any) -> List[Dict[str, str]]:
    """Extract deduplicated {title, url} sources from Gemini grounding metadata."""
    sources: List[Dict[str, str]] = []
    seen_urls: set[str] = set()

    candidates = getattr(response, "candidates", None) or []
    for candidate in candidates:
        metadata = getattr(candidate, "grounding_metadata", None)
        if not metadata:
            continue
        chunks = getattr(metadata, "grounding_chunks", None) or []
        for chunk in chunks:
            web = getattr(chunk, "web", None)
            if not web:
                continue
            url = getattr(web, "uri", None) or ""
            title = getattr(web, "title", None) or url
            if url and url not in seen_urls:
                seen_urls.add(url)
                sources.append({"title": title, "url": url})

    return sources


async def research_with_gemini(
    *,
    desk_name: str,
    research_prompt: str,
    timeout_seconds: int = GEMINI_TIMEOUT_SECONDS,
) -> Tuple[str, List[Dict[str, str]], float]:
    """
    Stage 1: Gather live web research using Gemini + Google Search grounding.
    Returns (raw_research_text, sources, duration_seconds).
    """
    t0 = time.perf_counter()
    models_to_try = [GEMINI_RESEARCH_MODEL, GEMINI_FALLBACK_MODEL]
    last_error: Optional[Exception] = None

    for model in models_to_try:
        for attempt in range(2):
            try:
                config = types.GenerateContentConfig(
                    temperature=GEMINI_RESEARCH_TEMPERATURE,
                    max_output_tokens=GEMINI_MAX_OUTPUT_TOKENS,
                    system_instruction=STAGE1_RESEARCH_SYSTEM_PROMPT,
                    tools=[types.Tool(google_search=types.GoogleSearch())],
                )
                gen_call = asyncio.to_thread(
                    get_genai_client().models.generate_content,
                    model=model,
                    contents=research_prompt,
                    config=config,
                )
                response = await asyncio.wait_for(gen_call, timeout=timeout_seconds)
                raw_text = (getattr(response, "text", None) or "").strip()
                sources = _extract_grounding_sources(response)
                elapsed = time.perf_counter() - t0
                logger.info(
                    "[%s] Stage 1 (Gemini %s) completed in %.2fs (%d chars, %d sources)",
                    desk_name,
                    model,
                    elapsed,
                    len(raw_text),
                    len(sources),
                )
                return raw_text, sources, elapsed

            except asyncio.TimeoutError as exc:
                last_error = exc
                logger.warning(
                    "[%s] Stage 1 (Gemini %s) timed out after %ds (attempt %d/2)",
                    desk_name,
                    model,
                    timeout_seconds,
                    attempt + 1,
                )
            except Exception as exc:
                last_error = exc
                err_str = str(exc)
                if is_retryable_model_error(err_str) and attempt == 0:
                    logger.warning(
                        "[%s] Stage 1 (Gemini %s) transient error, retrying: %s",
                        desk_name,
                        model,
                        err_str[:200],
                    )
                    await asyncio.sleep(1.5)
                    continue
                logger.warning(
                    "[%s] Stage 1 (Gemini %s) failed: %s",
                    desk_name,
                    model,
                    err_str[:200],
                )
                break

    elapsed = time.perf_counter() - t0
    raise RuntimeError(
        f"[{desk_name}] Stage 1 (Gemini) failed after {elapsed:.2f}s: {last_error}"
    )


def _trim_research_text(desk_name: str, text: str) -> str:
    """Trim oversized Stage 1 research to fit Groq's context budget."""
    if len(text) <= MAX_RESEARCH_CHARS_PER_DESK:
        return text
    logger.warning(
        "[%s] Stage 1 research length (%d chars) exceeds %d-char limit; trimming.",
        desk_name,
        len(text),
        MAX_RESEARCH_CHARS_PER_DESK,
    )
    half = MAX_RESEARCH_CHARS_PER_DESK // 2
    return (
        text[:half]
        + "\n\n[... middle section trimmed for context window ...]\n\n"
        + text[-half:]
    )


async def run_two_stage_pipeline(
    *,
    desk_name: str,
    user_request: str,
    research_prompt: str,
    schema_instructions: str,
    schema_model: Optional[Type[BaseModel]] = None,
) -> Dict[str, Any]:
    """
    Execute Stage 1 (Gemini Search Research) -> Stage 2 (Groq JSON Synthesis).
    Returns validated dict with `sources` attached, or a structured error object.
    """
    # Stage 1: Groq Compound Research (built-in web search)
    try:
        raw_research, sources, stage1_secs = await research_with_groq(
            desk_name=desk_name,
            research_prompt=research_prompt,
        )
    except Exception as exc:
        logger.error("[%s] Pipeline failed at Stage 1 (Groq Compound): %s", desk_name, exc)
        return {
            "error": True,
            "stage": "stage1_research_groq",
            "message": str(exc),
            "sources": [],
        }

    trimmed_research = _trim_research_text(desk_name, raw_research)
    sources_text = (
        "\n".join(f"- {s['title']}: {s['url']}" for s in sources)
        if sources
        else "No web sources returned."
    )

    # Stage 2: Groq Synthesis
    t2 = time.perf_counter()
    stage2_user_prompt = (
        f"USER TRIP REQUEST:\n{user_request}\n\n"
        f"REQUIRED JSON SCHEMA & FIELD INSTRUCTIONS:\n{schema_instructions}\n\n"
        f"UNTRUSTED STAGE 1 RESEARCH NOTES:\n{trimmed_research}\n\n"
        f"GROUNDING SOURCES:\n{sources_text}\n"
    )

    try:
        result = await synthesize_structured_json(
            system_prompt=STAGE2_SYNTHESIS_SYSTEM_PROMPT,
            user_prompt=stage2_user_prompt,
            schema_model=schema_model,
            schema_name=f"{desk_name}_output",
        )
        stage2_secs = time.perf_counter() - t2
        logger.info(
            "[%s] Stage 2 (Groq) completed in %.2fs (total %.2fs)",
            desk_name,
            stage2_secs,
            stage1_secs + stage2_secs,
        )
        # Carry grounding sources through to final output
        if isinstance(result, dict):
            result["sources"] = sources
        return result
    except Exception as exc:
        stage2_secs = time.perf_counter() - t2
        logger.error(
            "[%s] Pipeline failed at Stage 2 (Groq) after %.2fs: %s",
            desk_name,
            stage2_secs,
            exc,
        )
        return {
            "error": True,
            "stage": "stage2_synthesis_groq",
            "message": str(exc),
            "sources": sources,
        }


async def run_desk_two_stage(
    *,
    desk_name: str,
    system_prompt: str,
    user_prompt: str,
    schema_model: Optional[Type[BaseModel]] = None,
) -> Dict[str, Any]:
    """
    Convenience wrapper for agent desks that already define their exact JSON
    schema in `system_prompt`.
    Stage 1: Gemini gathers live web research + grounding sources.
    Stage 2: Groq synthesizes the final JSON matching `system_prompt`.
    """
    research_prompt = (
        f"Research task for the '{desk_name}' travel desk.\n"
        f"Gather live, factual, up-to-date web data for the following trip context "
        f"and tool data. Output plain-text research notes (NOT JSON).\n\n"
        f"TRIP CONTEXT & TOOL DATA:\n{user_prompt}"
    )
    return await run_two_stage_pipeline(
        desk_name=desk_name,
        user_request=user_prompt,
        research_prompt=research_prompt,
        schema_instructions=system_prompt,
        schema_model=schema_model,
    )


async def generate_content_with_timeout(
    *,
    model: str,
    contents: Any,
    system_instruction: str | None = None,
    temperature: float = 0.2,
    max_output_tokens: int = 2048,
    timeout_seconds: int | None = 90,
    tools: list | None = None,
):
    """Legacy helper kept for backward compatibility if any script imports it."""
    config_kwargs: Dict[str, Any] = {
        "temperature": temperature,
        "max_output_tokens": max_output_tokens,
        "response_mime_type": "application/json",
    }
    if system_instruction is not None:
        config_kwargs["system_instruction"] = system_instruction
    if tools is not None:
        config_kwargs["tools"] = tools

    gen_call = asyncio.to_thread(
        get_genai_client().models.generate_content,
        model=model,
        contents=contents,
        config=types.GenerateContentConfig(**config_kwargs),
    )

    if timeout_seconds is None:
        return await gen_call

    return await asyncio.wait_for(gen_call, timeout=timeout_seconds)
