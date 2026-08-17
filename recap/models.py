from __future__ import annotations

from enum import Enum
from typing import Iterable, Optional

from pydantic import BaseModel, Field


class Stage(str, Enum):
    INGEST = "INGEST"
    EXTRACTING = "EXTRACTING"
    TRANSCRIBING = "TRANSCRIBING"
    SCENE_DETECTION = "SCENE_DETECTION"
    FRAME_EXTRACTION = "FRAME_EXTRACTION"
    VISION_ANALYSIS = "VISION_ANALYSIS"
    SCENE_ANALYSIS = "SCENE_ANALYSIS"
    CHARACTER_ANALYSIS = "CHARACTER_ANALYSIS"
    EVENT_SELECTION = "EVENT_SELECTION"
    STORY_GENERATION = "STORY_GENERATION"
    COMPLETED = "COMPLETED"


STAGE_ORDER: list[Stage] = [
    Stage.INGEST,
    Stage.EXTRACTING,
    Stage.TRANSCRIBING,
    Stage.SCENE_DETECTION,
    Stage.FRAME_EXTRACTION,
    Stage.VISION_ANALYSIS,
    Stage.SCENE_ANALYSIS,
    Stage.CHARACTER_ANALYSIS,
    Stage.EVENT_SELECTION,
    Stage.STORY_GENERATION,
]


class RecapLevel(str, Enum):
    SHORT = "short"
    STANDARD = "standard"
    DETAILED = "detailed"
    FULL = "full"

    @property
    def target_minutes(self) -> Optional[int]:
        return {"short": 5, "standard": 10, "detailed": 20, "full": None}[self.value]

    @property
    def importance_floor(self) -> int:
        """Minimum scene importance (1-10) that survives into the recap."""
        return {"short": 8, "standard": 6, "detailed": 4, "full": 1}[self.value]


class MovieMeta(BaseModel):
    id: str
    title: str
    source_path: str
    duration: float = 0.0
    width: int = 0
    height: int = 0
    fps: float = 0.0
    language: Optional[str] = None
    has_audio: bool = True


class TranscriptSegment(BaseModel):
    index: int
    start: float
    end: float
    text: str
    speaker: Optional[str] = None


class Transcript(BaseModel):
    language: Optional[str] = None
    source: str = "whisper"
    segments: list[TranscriptSegment] = Field(default_factory=list)

    def between(self, start: float, end: float) -> list[TranscriptSegment]:
        """Segments whose midpoint falls inside [start, end)."""
        return [s for s in self.segments if start <= (s.start + s.end) / 2 < end]


class Scene(BaseModel):
    index: int
    start: float
    end: float
    frames: list[str] = Field(default_factory=list)

    @property
    def duration(self) -> float:
        return self.end - self.start


class SceneAnalysis(BaseModel):
    index: int
    start: float
    end: float
    location: str = "unknown"
    characters: list[str] = Field(default_factory=list)
    action: str = ""
    emotion: str = "neutral"
    importance: int = 1
    dialogue_excerpt: str = ""
    visual_note: str = ""


class Character(BaseModel):
    name: str
    aliases: list[str] = Field(default_factory=list)
    role: str = "supporting character"
    description: str = ""
    scene_indices: list[int] = Field(default_factory=list)

    @property
    def appearances(self) -> int:
        return len(self.scene_indices)


class Event(BaseModel):
    id: int
    scene_index: int
    start: float
    end: float
    description: str
    importance: int
    characters: list[str] = Field(default_factory=list)


class StoryChapter(BaseModel):
    index: int
    title: str
    beat: str
    start: float
    end: float
    scene_indices: list[int] = Field(default_factory=list)
    summary: str = ""


class Story(BaseModel):
    core: str = ""
    logline: str = ""
    main_characters: list[str] = Field(default_factory=list)
    main_conflict: str = ""
    setting: str = ""
    themes: list[str] = Field(default_factory=list)
    chapters: list[StoryChapter] = Field(default_factory=list)
    ending: str = ""


class RecapScript(BaseModel):
    level: RecapLevel
    hook: str = ""
    introduction: str = ""
    characters: str = ""
    body: list[str] = Field(default_factory=list)
    climax: str = ""
    ending: str = ""
    final_explanation: str = ""
    estimated_words: int = 0
    estimated_minutes: float = 0.0


class PipelineState(BaseModel):
    movie_id: str
    status: str = "QUEUED"
    current_stage: Optional[Stage] = None
    completed_stages: list[Stage] = Field(default_factory=list)
    progress: int = 0
    message: str = ""
    error: Optional[str] = None
    updated_at: str = ""
    vision: bool = False  # whether the cached results were produced with --vision

    def _sync_progress(self) -> None:
        self.progress = int(100 * len(self.completed_stages) / len(STAGE_ORDER))

    def mark_done(self, stage: Stage) -> None:
        if stage not in self.completed_stages:
            self.completed_stages.append(stage)
        self._sync_progress()

    def invalidate(self, stages: Iterable[Stage]) -> list[Stage]:
        """Drop cached stages so they run again. Returns the ones that were actually dropped."""
        dropped = [s for s in stages if s in self.completed_stages]
        self.completed_stages = [s for s in self.completed_stages if s not in dropped]
        self._sync_progress()
        return dropped

    def invalidate_from(self, stage: Stage) -> list[Stage]:
        cutoff = STAGE_ORDER.index(stage)
        return self.invalidate([s for s in STAGE_ORDER[cutoff:]])
