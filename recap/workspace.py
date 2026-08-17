from __future__ import annotations

import hashlib
import json
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional, Type, TypeVar

from pydantic import BaseModel

from .models import (
    Character,
    Event,
    MovieMeta,
    PipelineState,
    RecapScript,
    Scene,
    SceneAnalysis,
    Stage,
    Story,
    Transcript,
)

T = TypeVar("T", bound=BaseModel)


def slugify(text: str) -> str:
    slug = re.sub(r"[^a-z0-9]+", "-", text.lower()).strip("-")
    return slug[:48] or "movie"


def movie_id_for(path: Path) -> str:
    stat = path.stat()
    digest = hashlib.sha1(f"{path.resolve()}:{stat.st_size}".encode()).hexdigest()[:8]
    return f"{slugify(path.stem)}-{digest}"


class Workspace:
    """On-disk layout for one movie. Every stage reads and writes through here."""

    def __init__(self, root: Path, movie_id: str):
        self.root = root / movie_id
        self.movie_id = movie_id
        for sub in ("audio", "frames"):
            (self.root / sub).mkdir(parents=True, exist_ok=True)

    @property
    def audio_path(self) -> Path:
        return self.root / "audio" / "audio.wav"

    def frames_dir(self, scene_index: int) -> Path:
        d = self.root / "frames" / f"scene_{scene_index:04d}"
        d.mkdir(parents=True, exist_ok=True)
        return d

    def _path(self, name: str) -> Path:
        return self.root / name

    def _write_model(self, name: str, model: BaseModel) -> None:
        self._path(name).write_text(model.model_dump_json(indent=2), encoding="utf-8")

    def _read_model(self, name: str, cls: Type[T]) -> Optional[T]:
        p = self._path(name)
        if not p.exists():
            return None
        return cls.model_validate_json(p.read_text(encoding="utf-8"))

    def _write_list(self, name: str, items: list[BaseModel]) -> None:
        payload = [i.model_dump() for i in items]
        self._path(name).write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")

    def _read_list(self, name: str, cls: Type[T]) -> Optional[list[T]]:
        p = self._path(name)
        if not p.exists():
            return None
        return [cls.model_validate(i) for i in json.loads(p.read_text(encoding="utf-8"))]

    # meta / state
    def save_meta(self, meta: MovieMeta) -> None:
        self._write_model("movie.json", meta)

    def load_meta(self) -> Optional[MovieMeta]:
        return self._read_model("movie.json", MovieMeta)

    def save_state(self, state: PipelineState) -> None:
        state.updated_at = datetime.now(timezone.utc).isoformat(timespec="seconds")
        self._write_model("state.json", state)

    def load_state(self) -> PipelineState:
        state = self._read_model("state.json", PipelineState)
        return state or PipelineState(movie_id=self.movie_id)

    def has_stage(self, stage: Stage) -> bool:
        return stage in self.load_state().completed_stages

    # artifacts
    def save_transcript(self, t: Transcript) -> None:
        self._write_model("transcript.json", t)

    def load_transcript(self) -> Optional[Transcript]:
        return self._read_model("transcript.json", Transcript)

    def save_scenes(self, scenes: list[Scene]) -> None:
        self._write_list("scenes.json", scenes)

    def load_scenes(self) -> Optional[list[Scene]]:
        return self._read_list("scenes.json", Scene)

    def save_scene_analyses(self, items: list[SceneAnalysis]) -> None:
        self._write_list("scene_analysis.json", items)

    def load_scene_analyses(self) -> Optional[list[SceneAnalysis]]:
        return self._read_list("scene_analysis.json", SceneAnalysis)

    def save_vision_notes(self, notes: dict[int, str]) -> None:
        payload = {str(k): v for k, v in notes.items()}
        self._path("vision_notes.json").write_text(
            json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8"
        )

    def load_vision_notes(self) -> dict[int, str]:
        p = self._path("vision_notes.json")
        if not p.exists():
            return {}
        return {int(k): v for k, v in json.loads(p.read_text(encoding="utf-8")).items()}

    def save_characters(self, items: list[Character]) -> None:
        self._write_list("characters.json", items)

    def load_characters(self) -> Optional[list[Character]]:
        return self._read_list("characters.json", Character)

    def save_events(self, items: list[Event]) -> None:
        self._write_list("events.json", items)

    def load_events(self) -> Optional[list[Event]]:
        return self._read_list("events.json", Event)

    def save_story(self, story: Story) -> None:
        self._write_model("story.json", story)

    def load_story(self) -> Optional[Story]:
        return self._read_model("story.json", Story)

    def save_script(self, script: RecapScript) -> None:
        self._write_model("recap_script.json", script)

    def load_script(self) -> Optional[RecapScript]:
        return self._read_model("recap_script.json", RecapScript)

    def save_report(self, markdown: str) -> Path:
        p = self._path("recap.md")
        p.write_text(markdown, encoding="utf-8")
        return p
