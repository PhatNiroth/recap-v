from __future__ import annotations

import gc
import shutil
import weakref
from types import SimpleNamespace

import subprocess
import sys
from pathlib import Path

import pytest

from recap import report
from recap.analyst.extractive import ExtractiveAnalyst
from recap.config import Config
from recap.models import RecapLevel, Stage
from recap.pipeline import Pipeline
from recap.stages import media, transcribe
from recap.workspace import Workspace

REPO = Path(__file__).resolve().parent.parent
SAMPLE_VIDEO = REPO / "samples" / "demo_movie.mp4"
SAMPLE_SRT = REPO / "samples" / "demo_movie.srt"

needs_ffmpeg = pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="ffmpeg not installed")


@pytest.fixture(scope="session")
def sample() -> tuple[Path, Path]:
    if not SAMPLE_VIDEO.exists():
        subprocess.run(
            [sys.executable, str(REPO / "scripts" / "make_sample.py"), str(REPO / "samples")], check=True
        )
    return SAMPLE_VIDEO, SAMPLE_SRT


@pytest.fixture(scope="session")
def analysed(sample, tmp_path_factory) -> Workspace:
    """One full pipeline run, shared by the assertions below."""
    video, srt = sample
    config = Config(
        workspace=tmp_path_factory.mktemp("workspace"),
        provider="extractive",
        srt=srt,
        recap_level=RecapLevel.STANDARD,
    )
    return Pipeline(config, analyst=ExtractiveAnalyst()).run(video, title="Demo Movie")


@needs_ffmpeg
class TestMedia:
    def test_probe_reads_metadata(self, sample):
        meta = media.probe(sample[0])
        assert meta.duration > 200
        assert meta.width == 640 and meta.height == 360
        assert meta.has_audio

    def test_probe_rejects_a_missing_file(self):
        with pytest.raises(media.MediaError):
            media.probe(Path("/nonexistent/movie.mp4"))

    def test_probe_rejects_a_non_video(self, tmp_path):
        junk = tmp_path / "notes.txt"
        junk.write_text("not a movie")
        with pytest.raises(media.MediaError):
            media.probe(junk)

    def test_audio_extraction_produces_a_wav(self, sample, tmp_path):
        out = media.extract_audio(sample[0], tmp_path / "audio.wav")
        assert out.exists() and out.stat().st_size > 1000

    def test_scene_detection_finds_the_cuts(self, sample):
        scenes = media.detect_scenes(sample[0], threshold=27.0, min_seconds=12.0, duration=224.0)
        assert 4 <= len(scenes) <= 12, f"expected roughly 8 scenes, got {len(scenes)}"
        assert all(s.end > s.start for s in scenes)
        assert scenes[0].start == pytest.approx(0.0, abs=0.5)

    def test_scenes_are_contiguous_and_ordered(self, sample):
        scenes = media.detect_scenes(sample[0], threshold=27.0, min_seconds=12.0, duration=224.0)
        for previous, following in zip(scenes, scenes[1:]):
            assert following.start == pytest.approx(previous.end, abs=0.2)
            assert following.index == previous.index + 1

    def test_short_shots_get_merged(self, sample):
        scenes = media.detect_scenes(sample[0], threshold=27.0, min_seconds=45.0, duration=224.0)
        assert all(s.duration >= 20 for s in scenes[:-1])


class TestWhisperModelRelease:
    """The Whisper model must be dropped before the LLM stages claim the same VRAM.

    Exercised on CPU with fakes; the reference-lifetime behaviour is identical on CUDA.
    """

    def _fake_whisper(self, monkeypatch, *, batched: bool, fail: bool = False):
        """Report whether the model is already unreachable when gc.collect() is called.

        Checking after from_audio() returns would prove nothing: the locals die at return
        either way. The point is that VRAM is handed back *inside* the function.
        """
        import faster_whisper

        state: dict[str, object] = {}

        class FakeModel:
            def transcribe(self, audio, **kwargs):
                if fail:
                    raise RuntimeError("CUDA out of memory")
                return iter([]), SimpleNamespace(language="en", duration=1.0)

        class FakePipeline:
            def __init__(self, model):
                self.model = model  # the real pipeline holds the model too

            def transcribe(self, audio, **kwargs):
                return self.model.transcribe(audio, **kwargs)

        def build_model(*args, **kwargs):
            model = FakeModel()
            state["ref"] = weakref.ref(model)
            return model

        def observing_collect(*args, **kwargs):
            ref = state.get("ref")
            state["freed_at_collect"] = ref is not None and ref() is None

        state["real_collect"] = gc.collect
        monkeypatch.setattr(faster_whisper, "WhisperModel", build_model)
        monkeypatch.setattr(transcribe, "_batched", lambda model, device: FakePipeline(model) if batched else None)
        monkeypatch.setattr(gc, "collect", observing_collect)
        return state

    def test_model_is_freed_on_the_sequential_path(self, monkeypatch, tmp_path):
        state = self._fake_whisper(monkeypatch, batched=False)
        transcribe.from_audio(tmp_path / "a.wav", model_size="tiny", compute_type="int8", language="en")
        assert state["freed_at_collect"], "the segment generator still held the whisper model"

    def test_model_is_freed_on_the_batched_gpu_path(self, monkeypatch, tmp_path):
        state = self._fake_whisper(monkeypatch, batched=True)
        transcribe.from_audio(
            tmp_path / "a.wav", model_size="tiny", compute_type="float16", language="en", device="cuda"
        )
        assert state["freed_at_collect"], "the batched pipeline still held the whisper model"

    def test_a_failed_run_does_not_leak_the_model(self, monkeypatch, tmp_path):
        """On failure the model outlives the `finally`, but must not outlive the error.

        A raised exception keeps its traceback, and the traceback pins the frame locals
        that reference the model - so the del inside `finally` cannot free it there. It
        goes away as soon as the exception is discarded, which is the guarantee that
        matters: a failed transcription does not hold VRAM for the rest of the process.
        """
        state = self._fake_whisper(monkeypatch, batched=True, fail=True)
        try:
            transcribe.from_audio(tmp_path / "a.wav", model_size="tiny", compute_type="float16", language="en")
        except RuntimeError:
            pass
        state["real_collect"]()
        assert state["ref"]() is None, "an OOM mid-transcription leaked the whisper model"


class TestTranscript:
    def test_srt_import(self, sample):
        t = transcribe.from_srt(sample[1])
        assert len(t.segments) > 20
        assert t.segments[0].start >= 0
        assert all(s.text for s in t.segments)

    def test_srt_strips_styling_tags(self, tmp_path):
        path = tmp_path / "styled.srt"
        path.write_text("1\n00:00:01,000 --> 00:00:03,000\n<i>Hello</i> there\n", encoding="utf-8")
        assert transcribe.from_srt(path).segments[0].text == "Hello there"

    def test_windowing_by_time(self, sample):
        t = transcribe.from_srt(sample[1])
        window = t.between(0.0, 30.0)
        assert window
        assert all(0.0 <= (s.start + s.end) / 2 < 30.0 for s in window)

    def test_windows_do_not_overlap(self, sample):
        t = transcribe.from_srt(sample[1])
        first = {s.index for s in t.between(0.0, 60.0)}
        second = {s.index for s in t.between(60.0, 120.0)}
        assert not (first & second)


@needs_ffmpeg
class TestPipeline:
    def test_all_stages_complete(self, analysed):
        state = analysed.load_state()
        assert state.status == "COMPLETED"
        assert state.progress == 100
        assert state.error is None
        for stage in Stage:
            if stage is not Stage.COMPLETED:
                assert stage in state.completed_stages, stage

    def test_artifacts_are_written(self, analysed):
        for name in ("movie.json", "state.json", "transcript.json", "scenes.json",
                     "scene_analysis.json", "characters.json", "events.json",
                     "story.json", "recap_script.json"):
            assert (analysed.root / name).exists(), name

    def test_scene_analysis_covers_every_scene(self, analysed):
        scenes = analysed.load_scenes() or []
        analyses = analysed.load_scene_analyses() or []
        assert len(analyses) == len(scenes)
        assert [a.index for a in analyses] == [s.index for s in scenes]

    def test_importance_scores_are_in_range(self, analysed):
        assert all(1 <= a.importance <= 10 for a in analysed.load_scene_analyses() or [])

    def test_characters_are_found(self, analysed):
        names = {c.name for c in analysed.load_characters() or []}
        assert "John" in names, f"protagonist not detected; found {names}"
        assert len(names & {"Sarah", "David", "Doctor"}) >= 1, f"supporting cast missed; found {names}"

    def test_character_scene_indices_point_at_real_scenes(self, analysed):
        valid = {s.index for s in analysed.load_scenes() or []}
        for character in analysed.load_characters() or []:
            assert set(character.scene_indices) <= valid, character.name

    def test_events_are_a_strict_subset_ordered_in_time(self, analysed):
        analyses = analysed.load_scene_analyses() or []
        events = analysed.load_events() or []
        assert 0 < len(events) <= len(analyses)
        assert [e.start for e in events] == sorted(e.start for e in events)
        assert {e.scene_index for e in events} <= {a.index for a in analyses}

    def test_filler_is_dropped_before_plot(self, analysed):
        """The market scene is small talk; the warehouse reveal is the plot."""
        analyses = {a.index: a for a in analysed.load_scene_analyses() or []}
        kept = {e.scene_index for e in analysed.load_events() or []}
        dropped = set(analyses) - kept
        if dropped:
            assert max(analyses[i].importance for i in dropped) <= min(
                analyses[i].importance for i in kept
            ), "a dropped scene outranked a kept one"

    def test_story_has_chapters_in_order(self, analysed):
        story = analysed.load_story()
        assert story and story.chapters
        assert [c.start for c in story.chapters] == sorted(c.start for c in story.chapters)
        assert story.chapters[0].beat == "BEGINNING"
        assert story.chapters[-1].beat == "ENDING"

    def test_every_scene_belongs_to_a_chapter(self, analysed):
        story = analysed.load_story()
        covered = [i for c in story.chapters for i in c.scene_indices]
        assert sorted(covered) == sorted(a.index for a in analysed.load_scene_analyses() or [])
        assert len(covered) == len(set(covered)), "a scene landed in two chapters"

    def test_script_is_generated(self, analysed):
        script = analysed.load_script()
        assert script and script.body
        assert script.estimated_words > 0

    def test_report_renders(self, analysed):
        meta, story, script = analysed.load_meta(), analysed.load_story(), analysed.load_script()
        markdown = report.render(
            meta, story, analysed.load_characters() or [], analysed.load_events() or [],
            script, analysed.load_scene_analyses() or [],
        )
        assert "# Demo Movie" in markdown
        assert "## Main Characters" in markdown
        assert "## Key Events" in markdown

    def test_rerun_is_cached(self, analysed, sample):
        """A second run must not redo completed stages."""
        config = Config(workspace=analysed.root.parent, provider="extractive", srt=sample[1])
        seen: list[str] = []
        Pipeline(
            config,
            analyst=ExtractiveAnalyst(),
            on_progress=lambda stage, msg: seen.append(msg),
        ).run(sample[0], title="Demo Movie")
        assert "cached" in seen
        assert "running" not in seen

    def test_from_stage_reruns_the_tail(self, analysed, sample):
        config = Config(workspace=analysed.root.parent, provider="extractive", srt=sample[1])
        ran: list[Stage] = []
        Pipeline(
            config,
            analyst=ExtractiveAnalyst(),
            on_progress=lambda stage, msg: ran.append(stage) if msg == "running" else None,
        ).run(sample[0], title="Demo Movie", force_from=Stage.SCENE_ANALYSIS)
        assert Stage.SCENE_ANALYSIS in ran
        assert Stage.STORY_GENERATION in ran
        assert Stage.EXTRACTING not in ran


@needs_ffmpeg
class TestVisionPass:
    """Vision must run as one pass over all scenes, not interleaved with text calls.

    On an 8 GB card the text and vision models do not fit together, so interleaving
    makes Ollama swap models on every scene.
    """

    class RecordingAnalyst(ExtractiveAnalyst):
        def __init__(self):
            self.calls: list[str] = []

        def describe_frames(self, frames):
            self.calls.append("vision")
            return f"a frame showing {len(frames)} images"

        def analyze_scene(self, ctx):
            self.calls.append("text")
            analysis = super().analyze_scene(ctx)
            analysis.visual_note = ctx.visual_note
            return analysis

    def _run(self, sample, tmp_path, vision: bool):
        video, srt = sample
        analyst = self.RecordingAnalyst()
        config = Config(workspace=tmp_path / str(vision), provider="extractive", srt=srt, vision=vision)
        ws = Pipeline(config, analyst=analyst).run(video)
        return ws, analyst

    def test_all_vision_calls_precede_all_text_calls(self, sample, tmp_path):
        _, analyst = self._run(sample, tmp_path, vision=True)
        assert "vision" in analyst.calls and "text" in analyst.calls
        assert analyst.calls == sorted(analyst.calls, key=lambda c: 0 if c == "vision" else 1), (
            f"vision and text calls interleaved: {analyst.calls}"
        )

    def test_frames_are_extracted_and_notes_reach_scene_analysis(self, sample, tmp_path):
        ws, _ = self._run(sample, tmp_path, vision=True)
        assert any(s.frames for s in ws.load_scenes() or [])
        notes = ws.load_vision_notes()
        assert notes
        assert all(a.visual_note for a in ws.load_scene_analyses() or [] if a.index in notes)

    def test_vision_off_skips_frames_and_notes(self, sample, tmp_path):
        ws, analyst = self._run(sample, tmp_path, vision=False)
        assert "vision" not in analyst.calls
        assert ws.load_vision_notes() == {}
        assert not any(s.frames for s in ws.load_scenes() or [])


@needs_ffmpeg
class TestVisionCacheInvalidation:
    """Reusing one workspace across runs, which is where cached no-op stages bite."""

    def _run(self, sample, workspace, vision: bool):
        video, srt = sample
        analyst = TestVisionPass.RecordingAnalyst()
        config = Config(workspace=workspace, provider="extractive", srt=srt, vision=vision)
        ws = Pipeline(config, analyst=analyst).run(video)
        return ws, analyst

    def test_enabling_vision_later_actually_runs_it(self, sample, tmp_path):
        self._run(sample, tmp_path, vision=False)
        ws, analyst = self._run(sample, tmp_path, vision=True)
        assert "vision" in analyst.calls, "second run reused the cached no-vision stages"
        assert ws.load_vision_notes(), "no vision notes were produced"
        assert any(a.visual_note for a in ws.load_scene_analyses() or [])

    def test_disabling_vision_later_clears_the_notes(self, sample, tmp_path):
        self._run(sample, tmp_path, vision=True)
        ws, analyst = self._run(sample, tmp_path, vision=False)
        assert "vision" not in analyst.calls
        assert ws.load_vision_notes() == {}, "stale notes survived a no-vision run"
        assert not any(a.visual_note for a in ws.load_scene_analyses() or [])

    def test_unchanged_vision_setting_still_caches(self, sample, tmp_path):
        self._run(sample, tmp_path, vision=True)
        _, analyst = self._run(sample, tmp_path, vision=True)
        assert analyst.calls == [], "an unchanged run should reuse everything"

    def test_notes_do_not_survive_rescened_indices(self, sample, tmp_path):
        """Scene renumbering must not leave notes attached to the wrong scenes."""
        video, srt = sample
        self._run(sample, tmp_path, vision=True)
        coarse = Config(
            workspace=tmp_path, provider="extractive", srt=srt, vision=False, min_scene_seconds=60.0
        )
        ws = Pipeline(coarse, analyst=ExtractiveAnalyst()).run(video, force_from=Stage.SCENE_DETECTION)
        assert ws.load_vision_notes() == {}
        assert not any(a.visual_note for a in ws.load_scene_analyses() or [])


@needs_ffmpeg
def test_recap_level_changes_how_much_survives(sample, tmp_path):
    video, srt = sample
    kept = {}
    for level in (RecapLevel.SHORT, RecapLevel.FULL):
        config = Config(
            workspace=tmp_path / level.value, provider="extractive", srt=srt, recap_level=level
        )
        ws = Pipeline(config, analyst=ExtractiveAnalyst()).run(video)
        kept[level] = len(ws.load_events() or [])
    assert kept[RecapLevel.SHORT] < kept[RecapLevel.FULL]


@needs_ffmpeg
def test_video_without_audio_or_subtitles(tmp_path):
    """A silent clip must still produce scenes and a story, not crash."""
    silent = tmp_path / "silent.mp4"
    subprocess.run(
        ["ffmpeg", "-y", "-loglevel", "error", "-f", "lavfi",
         "-i", "testsrc=size=320x180:rate=10:duration=20", "-pix_fmt", "yuv420p", str(silent)],
        check=True,
    )
    config = Config(workspace=tmp_path / "ws", provider="extractive")
    ws = Pipeline(config, analyst=ExtractiveAnalyst()).run(silent)
    assert ws.load_state().status == "COMPLETED"
    assert ws.load_scenes()
    assert ws.load_story() is not None
