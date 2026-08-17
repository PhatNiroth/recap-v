from __future__ import annotations

import logging
from pathlib import Path
from typing import Callable, Optional

from .analyst import Analyst, SceneContext, build_analyst
from .config import Config
from .models import (
    STAGE_ORDER,
    MovieMeta,
    PipelineState,
    Stage,
    Transcript,
)
from .stages import media, story as story_stage, transcribe
from .workspace import Workspace

log = logging.getLogger(__name__)

ProgressFn = Callable[[Stage, str], None]


class Pipeline:
    """Runs the analysis stages in order, persisting after each one so a rerun resumes."""

    def __init__(
        self,
        config: Config,
        *,
        analyst: Optional[Analyst] = None,
        on_progress: Optional[ProgressFn] = None,
    ):
        self.config = config
        self._analyst = analyst
        self.on_progress = on_progress or (lambda stage, msg: None)

    @property
    def analyst(self) -> Analyst:
        if self._analyst is None:
            self._analyst = build_analyst(self.config)
        return self._analyst

    def run(self, source: Path, *, title: Optional[str] = None, force_from: Optional[Stage] = None) -> Workspace:
        meta = media.probe(source, title)
        ws = Workspace(self.config.workspace, meta.id)
        state = ws.load_state()
        state.movie_id = meta.id

        if force_from is not None:
            state.invalidate_from(force_from)

        # Turning --vision on or off changes what the frame and scene stages produce, but
        # their cached "done" marks look identical either way. Without this, enabling
        # --vision on an already-analysed movie silently reuses the run that had no frames.
        if state.vision != self.config.vision:
            dropped = state.invalidate(
                [Stage.FRAME_EXTRACTION, Stage.VISION_ANALYSIS, Stage.SCENE_ANALYSIS]
            )
            if dropped:
                self.on_progress(
                    Stage.FRAME_EXTRACTION,
                    f"vision {'enabled' if self.config.vision else 'disabled'}; re-running "
                    + ", ".join(s.value for s in dropped),
                )
            state.vision = self.config.vision

        state.error = None
        ws.save_meta(meta)
        ws.save_state(state)

        try:
            self._run_stages(ws, meta, state)
        except Exception as exc:
            state.status = "FAILED"
            state.error = f"{type(exc).__name__}: {exc}"
            ws.save_state(state)
            raise

        state.status = "COMPLETED"
        state.current_stage = Stage.COMPLETED
        state.progress = 100
        state.message = "Analysis complete"
        ws.save_state(state)
        return ws

    def _run_stages(self, ws: Workspace, meta: MovieMeta, state: PipelineState) -> None:
        steps: list[tuple[Stage, Callable[[], None]]] = [
            (Stage.INGEST, lambda: None),
            (Stage.EXTRACTING, lambda: self._extract_audio(ws, meta)),
            (Stage.TRANSCRIBING, lambda: self._transcribe(ws, meta)),
            (Stage.SCENE_DETECTION, lambda: self._detect_scenes(ws, meta)),
            (Stage.FRAME_EXTRACTION, lambda: self._extract_frames(ws, meta)),
            (Stage.VISION_ANALYSIS, lambda: self._analyze_frames(ws)),
            (Stage.SCENE_ANALYSIS, lambda: self._analyze_scenes(ws, meta)),
            (Stage.CHARACTER_ANALYSIS, lambda: self._analyze_characters(ws)),
            (Stage.EVENT_SELECTION, lambda: self._select_events(ws)),
            (Stage.STORY_GENERATION, lambda: self._generate_story(ws, meta)),
        ]

        for stage, run_stage in steps:
            if stage in state.completed_stages:
                self.on_progress(stage, "cached")
                continue
            state.current_stage = stage
            state.status = stage.value
            ws.save_state(state)
            self.on_progress(stage, "running")
            run_stage()
            state.mark_done(stage)
            ws.save_state(state)
            self.on_progress(stage, "done")

    # stages
    def _extract_audio(self, ws: Workspace, meta: MovieMeta) -> None:
        if self.config.srt is not None or not meta.has_audio:
            return
        media.extract_audio(Path(meta.source_path), ws.audio_path)

    def _transcribe(self, ws: Workspace, meta: MovieMeta) -> None:
        if self.config.srt is not None:
            transcript = transcribe.from_srt(self.config.srt)
        elif not meta.has_audio:
            transcript = Transcript(source="none", segments=[])
        else:
            transcript = transcribe.from_audio(
                ws.audio_path,
                model_size=self.config.resolved_whisper_model,
                compute_type=self.config.resolved_whisper_compute,
                device=self.config.resolved_device,
                batch_size=self.config.whisper_batch_size,
                language=self.config.language,
                on_progress=lambda done, total: self.on_progress(
                    Stage.TRANSCRIBING, f"{done / max(total, 1):.0%} of audio"
                ),
            )
        ws.save_transcript(transcript)

    def _detect_scenes(self, ws: Workspace, meta: MovieMeta) -> None:
        scenes = media.detect_scenes(
            Path(meta.source_path),
            threshold=self.config.scene_threshold,
            min_seconds=self.config.min_scene_seconds,
            duration=meta.duration,
        )
        if len(scenes) > self.config.max_scenes_analyzed:
            scenes = _downsample(scenes, self.config.max_scenes_analyzed)
        ws.save_scenes(scenes)
        self.on_progress(Stage.SCENE_DETECTION, f"{len(scenes)} scenes")

    def _extract_frames(self, ws: Workspace, meta: MovieMeta) -> None:
        if not self.config.vision:
            return
        scenes = ws.load_scenes() or []
        media.extract_frames(Path(meta.source_path), scenes, ws, self.config.frames_per_scene)
        ws.save_scenes(scenes)

    def _analyze_frames(self, ws: Workspace) -> None:
        """One pass over every scene with the vision model, before any text calls."""
        if not self.config.vision:
            # Clear rather than skip: notes from an earlier run are keyed to that run's
            # scene indices, and re-detection renumbers scenes.
            ws.save_vision_notes({})
            return
        scenes = ws.load_scenes() or []
        notes: dict[int, str] = {}
        for n, scene in enumerate(scenes, start=1):
            if not scene.frames:
                continue
            notes[scene.index] = self.analyst.describe_frames([Path(f) for f in scene.frames])
            if n % 5 == 0 or n == len(scenes):
                self.on_progress(Stage.VISION_ANALYSIS, f"scene {n}/{len(scenes)}")
                ws.save_vision_notes(notes)
        ws.save_vision_notes(notes)
        self.analyst.release_vision()

    def _analyze_scenes(self, ws: Workspace, meta: MovieMeta) -> None:
        scenes = ws.load_scenes() or []
        transcript = ws.load_transcript() or Transcript()
        vision_notes = ws.load_vision_notes()
        span = meta.duration or (scenes[-1].end if scenes else 1.0)

        analyses = []
        known: list[str] = []
        for n, scene in enumerate(scenes, start=1):
            dialogue = "\n".join(f"[{_ts(s.start)}] {s.text}" for s in transcript.between(scene.start, scene.end))
            ctx = SceneContext(
                index=scene.index,
                start=scene.start,
                end=scene.end,
                position=scene.start / span if span else 0.0,
                dialogue=dialogue,
                frames=[Path(f) for f in scene.frames],
                known_characters=known,
                visual_note=vision_notes.get(scene.index, ""),
            )
            analysis = self.analyst.analyze_scene(ctx)
            analyses.append(analysis)
            for name in analysis.characters:
                if name not in known:
                    known.append(name)
            if n % 5 == 0 or n == len(scenes):
                self.on_progress(Stage.SCENE_ANALYSIS, f"scene {n}/{len(scenes)}")
                ws.save_scene_analyses(analyses)
        ws.save_scene_analyses(analyses)

    def _analyze_characters(self, ws: Workspace) -> None:
        analyses = ws.load_scene_analyses() or []
        transcript = ws.load_transcript() or Transcript()
        text = "\n".join(s.text for s in transcript.segments)
        characters = self.analyst.resolve_characters(analyses, text)
        story_stage.attach_scene_indices(characters, analyses)
        ws.save_characters(characters)
        self.on_progress(Stage.CHARACTER_ANALYSIS, f"{len(characters)} characters")

    def _select_events(self, ws: Workspace) -> None:
        analyses = ws.load_scene_analyses() or []
        keep = self.config.scenes_kept_for(len(analyses))
        events = story_stage.select_events(analyses, self.config.recap_level, keep)
        ws.save_events(events)
        self.on_progress(Stage.EVENT_SELECTION, f"{len(events)} of {len(analyses)} scenes kept")

    def _generate_story(self, ws: Workspace, meta: MovieMeta) -> None:
        analyses = ws.load_scene_analyses() or []
        characters = ws.load_characters() or []
        events = ws.load_events() or []

        chapters = story_stage.build_chapters(analyses, self.analyst, meta.duration)
        story = self.analyst.build_story(chapters, characters, meta.title)
        ws.save_story(story)

        script = self.analyst.write_script(
            story, characters, [e.description for e in events], self.config.recap_level
        )
        ws.save_script(script)
        self.on_progress(Stage.STORY_GENERATION, f"{script.estimated_minutes} min script")


def _downsample(scenes, limit: int):
    """Keep the longest scenes when a film has more cuts than we will analyse."""
    keep = sorted(sorted(scenes, key=lambda s: -s.duration)[:limit], key=lambda s: s.start)
    for i, scene in enumerate(keep, start=1):
        scene.index = i
    return keep


def _ts(seconds: float) -> str:
    total = int(seconds)
    return f"{total // 60:02d}:{total % 60:02d}"
