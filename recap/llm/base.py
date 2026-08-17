from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any, Optional, Protocol


class LLMError(RuntimeError):
    pass


class LLMClient(Protocol):
    name: str
    supports_vision: bool

    def complete(self, prompt: str, *, system: str = "", json_mode: bool = False) -> str: ...

    def describe_images(self, images: list[Path], prompt: str) -> str: ...


def parse_json_object(raw: str) -> dict[str, Any]:
    """Pull the first JSON object out of a model response, tolerating prose and code fences."""
    text = raw.strip()
    fence = re.search(r"```(?:json)?\s*(.+?)```", text, re.DOTALL)
    if fence:
        text = fence.group(1).strip()
    try:
        value = json.loads(text)
    except json.JSONDecodeError:
        start = text.find("{")
        end = text.rfind("}")
        if start == -1 or end <= start:
            raise LLMError(f"no JSON object in model response: {raw[:200]!r}")
        try:
            value = json.loads(text[start : end + 1])
        except json.JSONDecodeError as exc:
            raise LLMError(f"malformed JSON in model response: {exc}") from exc
    if not isinstance(value, dict):
        raise LLMError(f"expected a JSON object, got {type(value).__name__}")
    return value


def coerce_str(value: Any, default: str = "") -> str:
    if isinstance(value, str):
        return value.strip()
    if isinstance(value, (int, float)):
        return str(value)
    if isinstance(value, list):
        return ", ".join(coerce_str(v) for v in value if v)
    return default


def coerce_str_list(value: Any) -> list[str]:
    if isinstance(value, str):
        parts = re.split(r"[,;]", value)
    elif isinstance(value, list):
        parts = [coerce_str(v) for v in value]
    else:
        return []
    return [p.strip() for p in parts if p and p.strip()]


def coerce_int(value: Any, default: int, lo: int, hi: int) -> int:
    try:
        n = int(round(float(value)))
    except (TypeError, ValueError):
        return default
    return max(lo, min(hi, n))


def build_client(*, model: str, vision_model: Optional[str], host: str, timeout: float) -> LLMClient:
    from .ollama import OllamaClient

    return OllamaClient(model=model, vision_model=vision_model, host=host, timeout=timeout)
