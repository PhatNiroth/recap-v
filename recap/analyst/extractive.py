from __future__ import annotations

import re
from collections import Counter
from pathlib import Path

from ..models import Character, RecapLevel, RecapScript, SceneAnalysis, Story, StoryChapter
from .base import ChapterContext, SceneContext, stamp_length

# Words that look like names (capitalised mid-sentence) but never are.
_NOT_NAMES = {
    "i", "i'm", "i'll", "i've", "i'd", "the", "a", "an", "and", "but", "or", "so", "if", "then", "than",
    "you", "your", "he", "she", "it", "we", "they", "me", "him", "her", "them", "this", "that", "these",
    "what", "when", "where", "why", "how", "who", "whom", "which", "yes", "no", "not", "okay", "ok",
    "oh", "ah", "hey", "hi", "hello", "please", "thanks", "thank", "sorry", "well", "just", "now",
    "here", "there", "come", "go", "get", "let", "look", "listen", "wait", "stop", "god", "jesus",
    # Honorifics only. Role-nouns like Doctor / Judge / Driver are kept: in films they are
    # often the character's only name, and the character stage drops the ones that are not.
    "sir", "madam", "mister", "miss", "mrs", "mr", "dr", "yeah", "yep", "nope", "hmm",
    "monday", "tuesday", "wednesday", "thursday", "friday", "saturday", "sunday",
    "january", "february", "march", "april", "may", "june", "july", "august", "september",
    "october", "november", "december", "one", "two", "three", "don't", "can't", "won't", "didn't",
}

# Signals that a scene carries plot weight rather than filler.
_PLOT_WORDS = {
    "kill": 3, "killed": 3, "murder": 3, "die": 3, "died": 3, "dead": 3, "death": 3,
    "truth": 3, "lied": 3, "lie": 2, "secret": 3, "betray": 3, "betrayed": 3,
    "father": 2, "mother": 2, "family": 2, "son": 2, "daughter": 2,
    "money": 2, "police": 2, "gun": 3, "blood": 2, "hospital": 2, "accident": 3,
    "love": 2, "marry": 2, "leave": 2, "leaving": 2, "goodbye": 2,
    "promise": 2, "revenge": 3, "sorry": 1, "help": 1, "please": 1,
    "why": 1, "who": 1, "everything": 1, "never": 1, "always": 1,
}

def detect_names(text: str) -> Counter[str]:
    """Capitalised tokens that are proper nouns rather than sentence openings."""
    counts: Counter[str] = Counter()
    mid_sentence: set[str] = set()
    for sentence in re.split(r"(?<=[.!?])\s+|\n", text):
        sentence = sentence.strip()
        if not sentence:
            continue
        # "[00:12] John: Ten years." - the label is a name, but the line after it starts
        # a fresh sentence, so its first word is capitalised by grammar rather than fact.
        speaker = re.match(r"(?:\[[^\]]*\]\s*)?([A-Z][A-Za-z'\-]{1,20})\s*:\s*", sentence)
        if speaker:
            name = speaker.group(1)
            if name.lower() not in _NOT_NAMES:
                counts[name] += 2
                mid_sentence.add(name)
            sentence = sentence[speaker.end() :]
            if not sentence:
                continue
        # "Sarah, don't go." / "John!" - a vocative opening is a name, not just capitalisation.
        # A trailing "?" is excluded: one-word questions ("Cut?") echo the previous line.
        vocative = re.match(r"([A-Z][a-zA-Z'\-]{2,})\s*[,!]", sentence)
        if vocative and vocative.group(1).lower() not in _NOT_NAMES:
            mid_sentence.add(vocative.group(1))
        for position, token in enumerate(re.findall(r"\b[A-Z][a-zA-Z'\-]{2,}\b", sentence)):
            if token.lower() in _NOT_NAMES:
                continue
            counts[token] += 1
            if position > 0 or not sentence.startswith(token):
                mid_sentence.add(token)
    # A word only ever seen opening a sentence is capitalised by grammar, not because it is a name.
    return Counter({name: n for name, n in counts.items() if name in mid_sentence})


def score_importance(dialogue: str, duration: float, position: float) -> int:
    words = dialogue.split()
    score = 1.0
    score += min(3.0, len(words) / 40.0)
    hits = sum(_PLOT_WORDS.get(w.strip(".,!?'\"").lower(), 0) for w in words)
    score += min(4.0, hits / 3.0)
    if duration >= 60:
        score += 1.0
    # Openings and endings carry the setup and the resolution.
    if position > 0.88 or position < 0.06:
        score += 1.5
    return max(1, min(10, round(score)))


class ExtractiveAnalyst:
    """Deterministic, LLM-free analysis. Runs anywhere; produces placeholder-grade prose.

    Used on its own for pipeline testing, and as the per-call fallback when an LLM request fails.
    """

    name = "extractive"

    def describe_frames(self, frames: list[Path]) -> str:
        return ""  # no model, nothing to see

    def release_vision(self) -> None:
        pass  # nothing was loaded

    def analyze_scene(self, ctx: SceneContext) -> SceneAnalysis:
        names = detect_names(ctx.dialogue)
        known = {k.lower(): k for k in ctx.known_characters}
        present = [known.get(n.lower(), n) for n, _ in names.most_common(4)]
        first_line = next((line.strip() for line in ctx.dialogue.splitlines() if line.strip()), "")
        action = _trim(re.sub(r"^\[[^\]]*\]\s*", "", first_line), 160) or "No dialogue; visual scene."
        return SceneAnalysis(
            index=ctx.index,
            start=ctx.start,
            end=ctx.end,
            location="unknown",
            characters=present,
            action=action,
            emotion="neutral",
            importance=score_importance(ctx.dialogue, ctx.end - ctx.start, ctx.position),
            dialogue_excerpt=ctx.dialogue[:400],
        )

    def resolve_characters(self, analyses: list[SceneAnalysis], transcript_text: str) -> list[Character]:
        scenes_by_name: dict[str, set[int]] = {}
        for a in analyses:
            for raw in a.characters:
                key = raw.strip()
                if not key or key.lower() in _NOT_NAMES:
                    continue
                scenes_by_name.setdefault(key, set()).add(a.index)

        mentions = detect_names(transcript_text)
        for name, count in mentions.items():
            if count >= 3:
                scenes_by_name.setdefault(name, set())

        ranked = sorted(scenes_by_name.items(), key=lambda kv: (-len(kv[1]), -mentions.get(kv[0], 0), kv[0]))
        characters: list[Character] = []
        for position, (name, scenes) in enumerate(ranked[:20]):
            if len(scenes) < 2 and mentions.get(name, 0) < 3:
                continue
            characters.append(
                Character(
                    name=name,
                    role=_guess_role(position),
                    description=f"Appears in {len(scenes)} scenes; named {mentions.get(name, 0)} times in dialogue.",
                    scene_indices=sorted(scenes),
                )
            )
        return characters

    def summarize_chapter(self, ctx: ChapterContext) -> StoryChapter:
        lines = [s.rstrip(".") for s in ctx.scene_summaries if s]
        summary = ". ".join(lines[:6]) + ("." if lines else "")
        return StoryChapter(
            index=ctx.index,
            title=ctx.beat.title(),
            beat=ctx.beat,
            start=ctx.start,
            end=ctx.end,
            summary=summary or "No dialogue or visual evidence in this part of the film.",
        )

    def build_story(self, chapters: list[StoryChapter], characters: list[Character], title: str) -> Story:
        lead = characters[0].name if characters else "the protagonist"
        rival = next((c.name for c in characters if c.role == "antagonist"), None)
        conflict = f"{lead} versus {rival}" if rival else f"{lead} versus their circumstances"
        return Story(
            core=f"A story centred on {lead}. " + (chapters[0].summary if chapters else ""),
            logline=f"{title}: a story centred on {lead}.",
            main_characters=[c.name for c in characters[:5]],
            main_conflict=conflict,
            setting="unknown",
            themes=[],
            chapters=chapters,
            ending=chapters[-1].summary if chapters else "",
        )

    def write_script(
        self, story: Story, characters: list[Character], beats: list[str], level: RecapLevel
    ) -> RecapScript:
        minutes = level.target_minutes
        keep = len(beats) if minutes is None else max(3, min(len(beats), minutes * 3))
        cast = ", ".join(f"{c.name} ({c.role})" for c in characters[:5])
        script = RecapScript(
            level=level,
            hook=story.logline,
            introduction=story.core,
            characters=f"The story follows {cast}." if cast else "",
            body=beats[:keep],
            climax=next((c.summary for c in story.chapters if c.beat == "CLIMAX"), ""),
            ending=story.ending,
            final_explanation=f"The central conflict is {story.main_conflict}.",
        )
        return stamp_length(script)


def _guess_role(position: int) -> str:
    return {0: "protagonist", 1: "antagonist", 2: "love interest"}.get(position, "supporting character")


def _trim(text: str, limit: int) -> str:
    text = text.strip()
    return text if len(text) <= limit else text[: limit - 1].rsplit(" ", 1)[0] + "…"
