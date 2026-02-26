"""
Centralised LLM configuration — Google Gemini.

All agent nodes import from here so model versions are changed in ONE place.
Never hardcode model strings inside node files.

Models:
  DETECTIVE_LLM  — gemini-2.0-flash  (fast, cheap, used for VisionInspector multimodal)
  JUDGE_LLM      — gemini-2.0-flash  (structured output per-criterion, called 3x in parallel)
  JUSTICE_LLM    — gemini-2.5-pro    (deepest reasoning, synthesis + conflict resolution)
"""

import os
from functools import lru_cache

from langchain_google_genai import ChatGoogleGenerativeAI


# ── Model identifiers ─────────────────────────────────────────────────────────
DETECTIVE_MODEL = "gemini-2.0-flash"
JUDGE_MODEL = "gemini-2.0-flash"
JUSTICE_MODEL = "gemini-2.5-pro"


@lru_cache(maxsize=None)
def get_detective_llm() -> ChatGoogleGenerativeAI:
    """Fast multimodal LLM for evidence collection (supports image input)."""
    return ChatGoogleGenerativeAI(
        model=DETECTIVE_MODEL,
        temperature=0,
        max_output_tokens=1024,
        google_api_key=os.environ["GOOGLE_API_KEY"],
    )


@lru_cache(maxsize=None)
def get_judge_llm() -> ChatGoogleGenerativeAI:
    """
    Judge LLM — used with .with_structured_output(JudicialOpinion).
    Low temperature for consistent structured scoring.
    """
    return ChatGoogleGenerativeAI(
        model=JUDGE_MODEL,
        temperature=0.2,
        max_output_tokens=2048,
        google_api_key=os.environ["GOOGLE_API_KEY"],
    )


@lru_cache(maxsize=None)
def get_justice_llm() -> ChatGoogleGenerativeAI:
    """
    Chief Justice LLM — deepest reasoning model for synthesis and conflict resolution.
    Higher token budget for full dissent summaries.
    """
    return ChatGoogleGenerativeAI(
        model=JUSTICE_MODEL,
        temperature=0,
        max_output_tokens=4096,
        google_api_key=os.environ["GOOGLE_API_KEY"],
    )
