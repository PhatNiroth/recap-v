from __future__ import annotations

import os
from pathlib import Path
from typing import Optional

from pydantic import BaseModel, Field

from .models import RecapLevel


def _env(key: str, default: str) -> str:
    return os.environ.get(f"RECAP_{key}", default)


class Config(BaseModel):
    workspace: Path = Field(default_factory=lambda: Path(_env("WORKSPACE", "workspace")))

    # reasoning
    provider: str = Field(default_factory=lambda: _env("PROVIDER", "ollama"))
    model: str = Field(default_factory=lambda: _env("MODEL", "qwen2.5:7b"))
    vision: bool = False
    vision_model: str = Field(default_factory=lambda: _env("VISION_MODEL", "llava:7b"))
    ollama_host: str = Field(default_factory=lambda: _env("OLLAMA_HOST", "http://localhost:11434"))
    llm_timeout: float = 300.0

    # hardware
    device: str = Field(default_factory=lambda: _env("DEVICE", "auto"))

    # transcription
    whisper_model: str = Field(default_factory=lambda: _env("WHISPER_MODEL", "auto"))
    whisper_compute: str = Field(default_factory=lambda: _env("WHISPER_COMPUTE", "auto"))
    whisper_batch_size: int = 8
    language: Optional[str] = None
    srt: Optional[Path] = None

    # scene detection
    scene_threshold: float = 27.0
    min_scene_seconds: float = 12.0
    frames_per_scene: int = 3

    # story shaping
    max_scenes_analyzed: int = 400
    recap_level: RecapLevel = RecapLevel.STANDARD

    @property
    def resolved_device(self) -> str:
        from .hardware import resolve_device

        return resolve_device(self.device)

    @property
    def resolved_whisper_model(self) -> str:
        from .hardware import resolve_whisper_model

        return resolve_whisper_model(self.whisper_model, self.resolved_device)

    @property
    def resolved_whisper_compute(self) -> str:
        from .hardware import resolve_compute_type

        return resolve_compute_type(self.whisper_compute, self.resolved_device)

    def scenes_kept_for(self, total_scenes: int) -> int:
        """How many scenes survive the importance filter at the chosen recap level."""
        ratio = {"short": 0.15, "standard": 0.3, "detailed": 0.55, "full": 1.0}[self.recap_level.value]
        return max(4, min(total_scenes, round(total_scenes * ratio)))
