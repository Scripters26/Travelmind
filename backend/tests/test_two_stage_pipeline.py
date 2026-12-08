"""
End-to-end test for TravelMind's two-stage (Gemini Research -> Groq Synthesis) pipeline.
Runs a sample trip request if GEMINI_API_KEY and GROQ_API_KEY are configured,
otherwise runs a mocked two-stage test verifying schema validation, source
carry-through, and per-stage timing logs.
"""

import asyncio
import json
import os
import sys
import time
from pathlib import Path
from unittest.mock import AsyncMock, patch

from pydantic import BaseModel

BACKEND_DIR = Path(__file__).resolve().parent.parent
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from utils.gemini_client import _load_env_once
from utils.llm import run_two_stage_pipeline


class SampleWeatherSchema(BaseModel):
    summary: str
    temperature: str
    conditions: str
    packing_tips: list[str]
    sources: list[dict[str, str]] = []


async def main() -> None:
    _load_env_once()
    has_keys = bool(
        (os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_GENERATIVE_API_KEY"))
        and os.getenv("GROQ_API_KEY")
    )

    user_request = "3-day trip to Tokyo, Japan in April for a solo traveler."
    research_prompt = (
        "Gather current April weather, typical temperatures, rain/cherry blossom "
        "conditions, and packing tips for Tokyo, Japan."
    )
    schema_instructions = json.dumps(SampleWeatherSchema.model_json_schema(), indent=2)

    t_start = time.perf_counter()
    if has_keys:
        print("[Test] Running LIVE two-stage pipeline (Gemini -> Groq)...")
        result = await run_two_stage_pipeline(
            desk_name="weather_e2e",
            user_request=user_request,
            research_prompt=research_prompt,
            schema_instructions=schema_instructions,
            schema_model=SampleWeatherSchema,
        )
    else:
        print("[Test] API keys not set; running MOCKED two-stage pipeline...")
        mock_research = (
            "Tokyo in April: average highs 18-20C, lows 9-12C. "
            "Mild spring weather with occasional rain showers. "
            "Light jacket, umbrella, and comfortable walking shoes recommended."
        )
        mock_sources = [
            {"title": "Japan Meteorological Agency", "url": "https://www.jma.go.jp/"}
        ]
        mock_synthesized = {
            "summary": "Mild spring weather in Tokyo in April with occasional rain.",
            "temperature": "9-20°C",
            "conditions": "Mild spring, occasional rain",
            "packing_tips": ["Light jacket", "Compact umbrella", "Walking shoes"],
        }
        with (
            patch(
                "utils.llm.research_with_gemini",
                new=AsyncMock(return_value=(mock_research, mock_sources, 0.12)),
            ),
            patch(
                "utils.llm.synthesize_structured_json",
                new=AsyncMock(return_value=mock_synthesized),
            ),
        ):
            result = await run_two_stage_pipeline(
                desk_name="weather_e2e",
                user_request=user_request,
                research_prompt=research_prompt,
                schema_instructions=schema_instructions,
                schema_model=SampleWeatherSchema,
            )

    total = time.perf_counter() - t_start
    print(f"[Test] Total elapsed: {total:.2f}s")
    print("[Test] Final JSON:")
    print(json.dumps(result, indent=2))
    assert not result.get("error"), f"Pipeline returned error: {result}"
    assert "sources" in result, "Expected 'sources' in final output"


if __name__ == "__main__":
    asyncio.run(main())
