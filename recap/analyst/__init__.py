from __future__ import annotations

from ..config import Config
from .base import Analyst, ChapterContext, SceneContext
from .extractive import ExtractiveAnalyst


def build_analyst(config: Config) -> Analyst:
    if config.provider == "extractive":
        return ExtractiveAnalyst()

    from ..llm.base import build_client
    from ..llm.ollama import OllamaClient
    from .llm import LLMAnalyst

    client = build_client(
        model=config.model,
        vision_model=config.vision_model if config.vision else None,
        host=config.ollama_host,
        timeout=config.llm_timeout,
    )
    if isinstance(client, OllamaClient):
        client.health_check()
    return LLMAnalyst(client, use_vision=config.vision)


__all__ = ["Analyst", "ChapterContext", "SceneContext", "build_analyst"]
