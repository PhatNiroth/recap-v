from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Protocol

from ..models import Character, RecapLevel, RecapScript, SceneAnalysis, Story, StoryChapter

WORDS_PER_MINUTE = 150


def stamp_length(script: RecapScript) -> RecapScript:
    words = sum(
        len(part.split())
        for part in [
            script.hook,
            script.introduction,
            script.characters,
            *script.body,
            script.climax,
            script.ending,
            script.final_explanation,
        ]
    )
    script.estimated_words = words
    script.estimated_minutes = round(words / WORDS_PER_MINUTE, 1)
    return script


@dataclass
class SceneContext:
    """Everything known about one scene before it is analysed."""

    index: int
    start: float
    end: float
    position: float  # 0.0 at the opening, 1.0 at the credits
    dialogue: str
    frames: list[Path] = field(default_factory=list)
    known_characters: list[str] = field(default_factory=list)
    visual_note: str = ""  # filled by the vision pass, if one ran


@dataclass
class ChapterContext:
    index: int
    beat: str
    start: float
    end: float
    scene_summaries: list[str]
    characters: list[str]


class Analyst(Protocol):
    """The reasoning layer. One implementation talks to an LLM, one is a deterministic fallback."""

    name: str

    def describe_frames(self, frames: list[Path]) -> str: ...

    def release_vision(self) -> None: ...

    def analyze_scene(self, ctx: SceneContext) -> SceneAnalysis: ...

    def resolve_characters(self, analyses: list[SceneAnalysis], transcript_text: str) -> list[Character]: ...

    def summarize_chapter(self, ctx: ChapterContext) -> StoryChapter: ...

    def build_story(self, chapters: list[StoryChapter], characters: list[Character], title: str) -> Story: ...

    def write_script(
        self, story: Story, characters: list[Character], beats: list[str], level: RecapLevel
    ) -> RecapScript: ...
