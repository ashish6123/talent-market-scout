"""Environment config and LLM helpers (retry + fallback model for structured output)."""
from __future__ import annotations

import logging
import os
from typing import TypeVar

from dotenv import load_dotenv
from langchain_google_genai import ChatGoogleGenerativeAI
from pydantic import BaseModel

load_dotenv()
log = logging.getLogger("scout")

PRIMARY_MODEL = os.getenv("GEMINI_MODEL", "gemini-3.8-flash")
FALLBACK_MODELS = [m.strip() for m in os.getenv("GEMINI_FALLBACK_MODEL", "").split(",") if m.strip()]

T = TypeVar("T", bound=BaseModel)


def get_llm(model: str | None = None, temperature: float = 0.0) -> ChatGoogleGenerativeAI:
    return ChatGoogleGenerativeAI(
        model=model or PRIMARY_MODEL,
        temperature=temperature,
        max_retries=2,
        timeout=90,
    )


class StructuredOutputError(RuntimeError):
    pass


def call_structured(schema: type[T], messages: list, attempts: int = 2) -> T:
    """Ask the model for a Pydantic object.

    Tries the primary model `attempts` times, then the fallback model once (if set).
    A response that does not validate against the schema counts as a failure.
    """
    models = [PRIMARY_MODEL] * attempts + FALLBACK_MODELS
    last_err: Exception | None = None
    for i, model in enumerate(models):
        try:
            result = get_llm(model).with_structured_output(schema).invoke(messages)
            if isinstance(result, schema):
                return result
            if isinstance(result, dict):
                return schema.model_validate(result)
            raise StructuredOutputError(f"model returned {type(result).__name__}, expected {schema.__name__}")
        except Exception as e:  # noqa: BLE001 - we retry on any model/parse error
            last_err = e
            log.warning("structured call %s failed (try %d, model %s): %s", schema.__name__, i + 1, model, e)
    raise StructuredOutputError(f"{schema.__name__}: all attempts failed: {last_err}")
