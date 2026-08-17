from __future__ import annotations

import logging
from pathlib import Path

from ..llm.base import LLMClient, LLMError, coerce_int, coerce_str, coerce_str_list, parse_json_object
from ..models import Character, RecapLevel, RecapScript, SceneAnalysis, Story, StoryChapter
from .base import ChapterContext, SceneContext, stamp_length
from .extractive import ExtractiveAnalyst

log = logging.getLogger(__name__)

SYSTEM = (
    "You are a film analyst. You read fragments of a movie and reconstruct its story. "
    "You answer only with valid JSON matching the requested keys. "
    "You never invent plot details that the evidence does not support; when evidence is thin, "
    "you say so plainly and keep the summary short."
)

VISION_PROMPT = (
    "These frames are sampled from one continuous scene of a movie. In two sentences, describe the "
    "setting, who is present, and what physically happens. Do not speculate about the wider plot."
)


class LLMAnalyst:
    """Hierarchical story understanding: scene -> chapter -> story -> script."""

    def __init__(self, client: LLMClient, *, use_vision: bool = False):
        self.client = client
        self.use_vision = use_vision and client.supports_vision
        self.name = f"llm({client.name})"
        self._fallback = ExtractiveAnalyst()

    def _json(self, prompt: str) -> dict:
        raw = self.client.complete(prompt, system=SYSTEM, json_mode=True)
        return parse_json_object(raw)

    def describe_frames(self, frames: list[Path]) -> str:
        """Run as its own pass over every scene, so the vision model loads once.

        Interleaving vision and text calls per scene makes a GPU that cannot hold both
        models swap them on every single scene.
        """
        if not self.use_vision or not frames:
            return ""
        try:
            return self.client.describe_images(frames[:3], VISION_PROMPT).strip()
        except LLMError as exc:
            log.warning("vision failed: %s", exc)
            return ""

    def release_vision(self) -> None:
        """Evict the vision model now that its pass is over, before the text model loads."""
        if self.use_vision and hasattr(self.client, "unload"):
            self.client.unload(self.client.vision_model)

    def analyze_scene(self, ctx: SceneContext) -> SceneAnalysis:
        visual_note = ctx.visual_note
        dialogue = ctx.dialogue.strip() or "(no dialogue in this scene)"
        known = ", ".join(ctx.known_characters[:15]) or "(none identified yet)"
        prompt = f"""Analyse one scene of a movie.

Scene {ctx.index} runs from {_ts(ctx.start)} to {_ts(ctx.end)}, which is {ctx.position:.0%} of the way through the film.

DIALOGUE:
{dialogue}

WHAT IS ON SCREEN:
{visual_note or "(no visual analysis available)"}

CHARACTERS ALREADY SEEN ELSEWHERE IN THIS FILM:
{known}

Reply with JSON:
{{
  "location": "short phrase, e.g. hospital room, city street; 'unknown' if unclear",
  "characters": ["names of people present; reuse names from the known list when they match"],
  "action": "one sentence: what actually happens in this scene, in the present tense",
  "emotion": "one word for the dominant mood",
  "importance": 1-10 integer
}}

Score importance by how much the scene matters to understanding the plot:
10 = the story cannot be understood without it (a revelation, a death, the climax)
7-9 = a major turning point or a decision that redirects the story
4-6 = meaningful development of a character or the conflict
1-3 = filler, travel, small talk, establishing shots"""

        try:
            data = self._json(prompt)
        except LLMError as exc:
            log.warning("scene %d analysis failed (%s); using extractive fallback", ctx.index, exc)
            analysis = self._fallback.analyze_scene(ctx)
            analysis.visual_note = visual_note
            return analysis

        return SceneAnalysis(
            index=ctx.index,
            start=ctx.start,
            end=ctx.end,
            location=coerce_str(data.get("location"), "unknown") or "unknown",
            characters=coerce_str_list(data.get("characters")),
            action=coerce_str(data.get("action")),
            emotion=coerce_str(data.get("emotion"), "neutral") or "neutral",
            importance=coerce_int(data.get("importance"), 3, 1, 10),
            dialogue_excerpt=ctx.dialogue[:400],
            visual_note=visual_note,
        )

    def resolve_characters(self, analyses: list[SceneAnalysis], transcript_text: str) -> list[Character]:
        raw = self._fallback.resolve_characters(analyses, transcript_text)
        if not raw:
            return []

        roster = "\n".join(
            f"- {c.name}: appears in {c.appearances} scenes" for c in sorted(raw, key=lambda c: -c.appearances)[:40]
        )
        beats = "\n".join(f"- {a.action}" for a in sorted(analyses, key=lambda a: -a.importance)[:25] if a.action)
        prompt = f"""Here are the names detected across a movie, with how often each appears:

{roster}

The most important things that happen in the film:
{beats}

Merge duplicates and nicknames into one entry per real person, drop anything that is not a
character (places, objects, transcription noise), and assign each a role.

Reply with JSON:
{{"characters": [
  {{"name": "canonical name",
    "aliases": ["other names used for the same person"],
    "role": "protagonist | antagonist | love interest | supporting character | minor character",
    "description": "one sentence on who they are and what they want"}}
]}}"""

        try:
            data = self._json(prompt)
        except LLMError as exc:
            log.warning("character resolution failed (%s); using extractive fallback", exc)
            return raw

        by_name = {c.name.lower(): c for c in raw}
        resolved: list[Character] = []
        for item in data.get("characters", []):
            if not isinstance(item, dict):
                continue
            name = coerce_str(item.get("name"))
            if not name:
                continue
            aliases = coerce_str_list(item.get("aliases"))
            scenes: set[int] = set()
            for key in [name, *aliases]:
                source = by_name.get(key.lower())
                if source:
                    scenes.update(source.scene_indices)
            resolved.append(
                Character(
                    name=name,
                    aliases=aliases,
                    role=coerce_str(item.get("role"), "supporting character") or "supporting character",
                    description=coerce_str(item.get("description")),
                    scene_indices=sorted(scenes),
                )
            )
        return resolved or raw

    def summarize_chapter(self, ctx: ChapterContext) -> StoryChapter:
        scenes = "\n".join(f"- {s}" for s in ctx.scene_summaries if s)
        prompt = f"""These are the events of one stretch of a movie, in order.
This stretch is the "{ctx.beat}" part of the film ({_ts(ctx.start)} to {_ts(ctx.end)}).

{scenes}

Write this section of the story as continuous prose: what happens and why it matters.
Connect the events causally instead of listing them. Drop filler. 3-5 sentences.

Reply with JSON:
{{"title": "a short title for this part of the story", "summary": "the prose"}}"""

        try:
            data = self._json(prompt)
            title = coerce_str(data.get("title")) or ctx.beat.title()
            summary = coerce_str(data.get("summary"))
        except LLMError as exc:
            log.warning("chapter %d summary failed (%s); using extractive fallback", ctx.index, exc)
            return self._fallback.summarize_chapter(ctx)

        return StoryChapter(
            index=ctx.index,
            title=title,
            beat=ctx.beat,
            start=ctx.start,
            end=ctx.end,
            summary=summary,
        )

    def build_story(self, chapters: list[StoryChapter], characters: list[Character], title: str) -> Story:
        chapter_text = "\n\n".join(f"[{c.beat}] {c.title}\n{c.summary}" for c in chapters)
        cast = "\n".join(f"- {c.name} ({c.role}): {c.description}" for c in characters[:12])
        prompt = f"""Here is the full story of the movie "{title}", section by section:

{chapter_text}

CAST:
{cast}

Now state the story as a whole. Reply with JSON:
{{
  "core": "2-3 sentences naming the protagonist, what they discover or want, and what stands in their way",
  "logline": "one sentence, the way a film festival programme would describe it",
  "main_characters": ["the 3-5 characters that matter to the plot"],
  "main_conflict": "X versus Y, plus one clause on what is at stake",
  "setting": "where and when the story takes place",
  "themes": ["2-4 themes"],
  "ending": "3-4 sentences on how it actually ends, including the resolution. Do not be coy: state what happens."
}}"""

        try:
            data = self._json(prompt)
        except LLMError as exc:
            log.warning("story synthesis failed (%s); using extractive fallback", exc)
            return self._fallback.build_story(chapters, characters, title)

        return Story(
            core=coerce_str(data.get("core")),
            logline=coerce_str(data.get("logline")),
            main_characters=coerce_str_list(data.get("main_characters")) or [c.name for c in characters[:5]],
            main_conflict=coerce_str(data.get("main_conflict")),
            setting=coerce_str(data.get("setting")),
            themes=coerce_str_list(data.get("themes")),
            chapters=chapters,
            ending=coerce_str(data.get("ending")),
        )

    def write_script(
        self, story: Story, characters: list[Character], beats: list[str], level: RecapLevel
    ) -> RecapScript:
        minutes = level.target_minutes
        target_words = int((minutes or max(6, len(beats) // 2)) * 150)
        cast = "\n".join(f"- {c.name} ({c.role}): {c.description}" for c in characters[:8])
        beat_text = "\n".join(f"- {b}" for b in beats)
        length_rule = (
            f"The whole narration must be about {target_words} words so it reads aloud in {minutes} minutes."
            if minutes
            else f"Cover every beat below in full. Aim for roughly {target_words} words."
        )

        prompt = f"""Write a narration script for a movie recap video.

MOVIE CORE: {story.core}
CONFLICT: {story.main_conflict}
ENDING: {story.ending}

CAST:
{cast}

EVENTS IN ORDER:
{beat_text}

{length_rule}

Write for a viewer who has never seen the film and wants to understand the story, not a
teaser for someone deciding whether to watch it. Use present tense. Spoil the ending -
that is the point. Do not address the audience with "in this video" or ask them to subscribe.

Reply with JSON:
{{
  "hook": "1-2 sentences that make someone keep watching, built on the most striking thing in the story",
  "introduction": "2-3 sentences setting up the world and the protagonist",
  "characters": "2-3 sentences introducing the people who matter",
  "body": ["one paragraph per story beat, in chronological order, causally connected"],
  "climax": "the confrontation or revelation the story has been building to",
  "ending": "how it resolves",
  "final_explanation": "2-3 sentences on what the story was really about"
}}"""

        try:
            data = self._json(prompt)
        except LLMError as exc:
            log.warning("script generation failed (%s); using extractive fallback", exc)
            return self._fallback.write_script(story, characters, beats, level)

        body = [coerce_str(p) for p in data.get("body", []) if coerce_str(p)]
        script = RecapScript(
            level=level,
            hook=coerce_str(data.get("hook")),
            introduction=coerce_str(data.get("introduction")),
            characters=coerce_str(data.get("characters")),
            body=body,
            climax=coerce_str(data.get("climax")),
            ending=coerce_str(data.get("ending")),
            final_explanation=coerce_str(data.get("final_explanation")),
        )
        return stamp_length(script)


def _ts(seconds: float) -> str:
    total = int(seconds)
    return f"{total // 3600:02d}:{(total % 3600) // 60:02d}:{total % 60:02d}"
