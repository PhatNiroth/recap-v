from __future__ import annotations

from ..analyst import Analyst, ChapterContext
from ..models import Character, Event, RecapLevel, SceneAnalysis, StoryChapter

# Where each dramatic beat sits in a film, as a fraction of its runtime.
BEAT_BOUNDARIES: list[tuple[str, float]] = [
    ("BEGINNING", 0.15),
    ("FIRST CONFLICT", 0.35),
    ("MAJOR TURNING POINT", 0.55),
    ("ESCALATION", 0.78),
    ("CLIMAX", 0.92),
    ("ENDING", 1.01),
]


def select_events(analyses: list[SceneAnalysis], level: RecapLevel, keep: int) -> list[Event]:
    """Drop the filler. This is what turns a transcript into a recap."""
    candidates = [a for a in analyses if a.importance >= level.importance_floor and a.action]
    if len(candidates) < 4:
        candidates = sorted([a for a in analyses if a.action], key=lambda a: -a.importance)[:keep]
    ranked = sorted(candidates, key=lambda a: (-a.importance, a.start))[:keep]
    ordered = sorted(ranked, key=lambda a: a.start)
    return [
        Event(
            id=i + 1,
            scene_index=a.index,
            start=a.start,
            end=a.end,
            description=a.action,
            importance=a.importance,
            characters=a.characters,
        )
        for i, a in enumerate(ordered)
    ]


def build_chapters(analyses: list[SceneAnalysis], analyst: Analyst, duration: float) -> list[StoryChapter]:
    groups = _group_by_beat(analyses, duration)
    chapters: list[StoryChapter] = []
    for i, (beat, scenes) in enumerate(groups):
        ctx = ChapterContext(
            index=i + 1,
            beat=beat,
            start=scenes[0].start,
            end=scenes[-1].end,
            scene_summaries=[s.action for s in scenes if s.action],
            characters=sorted({c for s in scenes for c in s.characters}),
        )
        chapter = analyst.summarize_chapter(ctx)
        chapter.scene_indices = [s.index for s in scenes]
        chapters.append(chapter)
    return chapters


def _group_by_beat(analyses: list[SceneAnalysis], duration: float) -> list[tuple[str, list[SceneAnalysis]]]:
    ordered = sorted(analyses, key=lambda a: a.start)
    if not ordered:
        return []

    span = duration or ordered[-1].end or 1.0
    beats = BEAT_BOUNDARIES if len(ordered) >= len(BEAT_BOUNDARIES) else _collapse(len(ordered))

    groups: list[tuple[str, list[SceneAnalysis]]] = []
    remaining = list(ordered)
    for position, (beat, upper) in enumerate(beats):
        is_last = position == len(beats) - 1
        if is_last:
            taken, remaining = remaining, []
        else:
            cut = next((i for i, a in enumerate(remaining) if (a.start + a.end) / 2 / span >= upper), len(remaining))
            # Every later beat still needs at least one scene.
            cut = min(max(cut, 1), max(1, len(remaining) - (len(beats) - position - 1)))
            taken, remaining = remaining[:cut], remaining[cut:]
        if taken:
            groups.append((beat, taken))
    return groups


def _collapse(scene_count: int) -> list[tuple[str, float]]:
    """Short films do not have six distinct acts.

    Never return more beats than there are scenes: a beat with no scenes is dropped later,
    which would silently leave the story with no ENDING chapter.
    """
    if scene_count <= 1:
        return [("COMPLETE STORY", 1.01)]
    if scene_count <= 2:
        return [("BEGINNING", 0.5), ("ENDING", 1.01)]
    if scene_count <= 4:
        return [("BEGINNING", 0.3), ("MAJOR TURNING POINT", 0.7), ("ENDING", 1.01)]
    return [("BEGINNING", 0.25), ("FIRST CONFLICT", 0.5), ("CLIMAX", 0.85), ("ENDING", 1.01)]


def attach_scene_indices(characters: list[Character], analyses: list[SceneAnalysis]) -> None:
    """Re-scan scenes for each resolved character, including their aliases."""
    for character in characters:
        keys = {character.name.lower(), *(a.lower() for a in character.aliases)}
        found = {a.index for a in analyses if any(c.lower() in keys for c in a.characters)}
        character.scene_indices = sorted(found | set(character.scene_indices))
