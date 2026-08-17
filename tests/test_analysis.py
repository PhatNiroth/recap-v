from __future__ import annotations

import pytest

from recap import hardware
from recap.analyst.base import SceneContext, stamp_length
from recap.analyst.extractive import ExtractiveAnalyst, detect_names, score_importance
from recap.config import Config
from recap.llm.base import LLMError, coerce_int, coerce_str_list, parse_json_object
from recap.models import RecapLevel, RecapScript, SceneAnalysis
from recap.stages.story import BEAT_BOUNDARIES, _collapse, _group_by_beat, select_events


class TestNameDetection:
    def test_finds_names_used_mid_sentence(self):
        names = detect_names("I saw John yesterday. He told me about David.")
        assert set(names) >= {"John", "David"}

    def test_finds_vocatives(self):
        names = detect_names("Sarah, don't go. David! Listen to me.")
        assert set(names) >= {"Sarah", "David"}

    def test_a_lone_sentence_initial_mention_is_not_enough(self):
        # Indistinguishable from ordinary capitalisation in isolation; a real
        # transcript names the same person mid-sentence or as a vocative somewhere.
        assert "Sarah" not in detect_names("Sarah told me about it.")

    def test_ignores_sentence_openers_that_are_not_names(self):
        names = detect_names("The car broke down. When did that happen? Nothing works here.")
        assert names == {}

    def test_ignores_common_interjections(self):
        assert detect_names("Okay. Please. Yeah, hello there.") == {}

    def test_reads_speaker_labels(self):
        names = detect_names("John: Where are you going?\nSarah: I am leaving.")
        assert names["John"] >= 2 and names["Sarah"] >= 2

    def test_word_after_a_speaker_label_is_not_a_name(self):
        names = detect_names("John: Ten years. Nothing changed.\nJohn: Keep the change.")
        assert set(names) == {"John"}, f"leaked non-names: {set(names) - {'John'}}"

    def test_handles_a_timestamped_speaker_label(self):
        names = detect_names("[00:12] John: Ten years.\n[00:20] Vendor: Keep the change.")
        assert set(names) == {"John", "Vendor"}, f"leaked: {set(names) - {'John', 'Vendor'}}"

    def test_one_word_echo_question_is_not_a_name(self):
        # "Cut?" echoes the previous speaker; it is not someone being addressed.
        assert "Cut" not in detect_names("[00:50] John: Cut? Someone did this to him?")

    def test_name_only_ever_opening_a_sentence_is_dropped(self):
        # Nothing distinguishes this from ordinary capitalisation.
        assert "Yesterday" not in detect_names("Yesterday was hard. Yesterday is gone.")


class TestImportance:
    def test_plot_words_outrank_small_talk(self):
        dramatic = score_importance("He killed my father and hid the truth. It was murder.", 60, 0.5)
        chatter = score_importance("Two kilos of rice please. Keep the change.", 60, 0.5)
        assert dramatic > chatter

    def test_stays_in_range(self):
        assert score_importance("", 0, 0.0) >= 1
        assert score_importance("kill die death truth secret betray " * 50, 600, 0.95) <= 10

    def test_endings_are_weighted_up(self):
        text = "We should talk about this later."
        assert score_importance(text, 30, 0.95) > score_importance(text, 30, 0.5)


class TestExtractiveAnalyst:
    def test_analyzes_a_scene(self):
        analyst = ExtractiveAnalyst()
        ctx = SceneContext(
            index=1,
            start=0.0,
            end=30.0,
            position=0.1,
            dialogue="Doctor: Your father was in an accident.\nJohn: How bad is it?",
            known_characters=[],
        )
        result = analyst.analyze_scene(ctx)
        assert result.index == 1
        assert 1 <= result.importance <= 10
        assert "John" in result.characters or "Doctor" in result.characters

    def test_reuses_known_character_casing(self):
        analyst = ExtractiveAnalyst()
        ctx = SceneContext(
            index=2, start=0.0, end=10.0, position=0.5,
            dialogue="I spoke to JOHN about it. JOHN was angry.",
            known_characters=["John"],
        )
        assert "John" in analyst.analyze_scene(ctx).characters

    def test_empty_dialogue_does_not_crash(self):
        analyst = ExtractiveAnalyst()
        ctx = SceneContext(index=1, start=0.0, end=5.0, position=0.0, dialogue="")
        result = analyst.analyze_scene(ctx)
        assert result.characters == []
        assert result.action

    def test_resolve_characters_ranks_by_appearances(self):
        analyses = [
            SceneAnalysis(index=i, start=i * 10, end=i * 10 + 10, characters=["John"] + (["Sarah"] if i < 2 else []))
            for i in range(5)
        ]
        characters = ExtractiveAnalyst().resolve_characters(analyses, "John and Sarah spoke. John left.")
        assert characters[0].name == "John"
        assert characters[0].role == "protagonist"


class TestBeatGrouping:
    def _analyses(self, n: int, span: float = 100.0) -> list[SceneAnalysis]:
        step = span / n
        return [
            SceneAnalysis(index=i + 1, start=i * step, end=(i + 1) * step, action=f"event {i}")
            for i in range(n)
        ]

    def test_every_scene_lands_in_exactly_one_chapter(self):
        analyses = self._analyses(30)
        groups = _group_by_beat(analyses, 100.0)
        placed = [s.index for _, scenes in groups for s in scenes]
        assert sorted(placed) == [a.index for a in analyses]

    def test_chapters_stay_in_chronological_order(self):
        groups = _group_by_beat(self._analyses(30), 100.0)
        starts = [scenes[0].start for _, scenes in groups]
        assert starts == sorted(starts)

    def test_short_films_get_fewer_beats(self):
        assert len(_group_by_beat(self._analyses(2), 100.0)) == 2
        assert len(_group_by_beat(self._analyses(30), 100.0)) == 6

    def test_no_empty_chapters(self):
        for count in range(1, 20):
            groups = _group_by_beat(self._analyses(count), 100.0)
            assert all(scenes for _, scenes in groups), count

    def test_no_beat_is_silently_dropped(self):
        """A dropped final beat would make story.ending hold the beginning's summary."""
        for count in range(1, 20):
            analyses = self._analyses(count)
            expected = BEAT_BOUNDARIES if count >= len(BEAT_BOUNDARIES) else _collapse(count)
            groups = _group_by_beat(analyses, 100.0)
            assert [b for b, _ in groups] == [b for b, _ in expected], count

    def test_single_scene_is_not_labelled_as_only_the_beginning(self):
        groups = _group_by_beat(self._analyses(1), 20.0)
        assert len(groups) == 1
        assert groups[0][0] == "COMPLETE STORY"
        assert len(groups[0][1]) == 1

    def test_handles_zero_duration_metadata(self):
        assert _group_by_beat(self._analyses(8), 0.0)

    def test_empty_input(self):
        assert _group_by_beat([], 100.0) == []


class TestEventSelection:
    def _analyses(self) -> list[SceneAnalysis]:
        return [
            SceneAnalysis(index=i + 1, start=i * 10, end=i * 10 + 10, action=f"event {i}", importance=imp)
            for i, imp in enumerate([2, 9, 1, 10, 3, 8, 4, 10])
        ]

    def test_keeps_only_important_scenes_and_orders_them_chronologically(self):
        events = select_events(self._analyses(), RecapLevel.SHORT, keep=4)
        assert [e.start for e in events] == sorted(e.start for e in events)
        assert all(e.importance >= 8 for e in events)

    def test_detailed_keeps_more_than_short(self):
        analyses = self._analyses()
        short = select_events(analyses, RecapLevel.SHORT, keep=3)
        detailed = select_events(analyses, RecapLevel.DETAILED, keep=7)
        assert len(detailed) > len(short)

    def test_falls_back_when_nothing_clears_the_bar(self):
        flat = [
            SceneAnalysis(index=i + 1, start=i * 10, end=i * 10 + 10, action="x", importance=1)
            for i in range(6)
        ]
        assert len(select_events(flat, RecapLevel.SHORT, keep=4)) == 4

    def test_ids_are_sequential(self):
        events = select_events(self._analyses(), RecapLevel.DETAILED, keep=6)
        assert [e.id for e in events] == list(range(1, len(events) + 1))


class TestJSONParsing:
    def test_plain_object(self):
        assert parse_json_object('{"a": 1}') == {"a": 1}

    def test_code_fence(self):
        assert parse_json_object('```json\n{"a": 1}\n```') == {"a": 1}

    def test_prose_around_the_object(self):
        assert parse_json_object('Sure! {"a": 1} Hope that helps.') == {"a": 1}

    def test_rejects_a_bare_array(self):
        with pytest.raises(LLMError):
            parse_json_object("[1, 2, 3]")

    def test_rejects_garbage(self):
        with pytest.raises(LLMError):
            parse_json_object("I cannot help with that.")


class TestCoercion:
    def test_str_list_from_a_comma_string(self):
        assert coerce_str_list("John, Sarah; David") == ["John", "Sarah", "David"]

    def test_str_list_drops_blanks(self):
        assert coerce_str_list(["John", "", None, "Sarah"]) == ["John", "Sarah"]

    def test_int_clamps_and_defaults(self):
        assert coerce_int("11", 3, 1, 10) == 10
        assert coerce_int("not a number", 3, 1, 10) == 3
        assert coerce_int(7.6, 3, 1, 10) == 8


class TestHardwareResolution:
    """GPU selection must degrade to CPU rather than fail on a machine without CUDA."""

    def _patch_gpus(self, monkeypatch, count: int):
        monkeypatch.setattr(hardware, "cuda_device_count", lambda: count)

    def test_auto_picks_cuda_when_present(self, monkeypatch):
        self._patch_gpus(monkeypatch, 1)
        assert hardware.resolve_device("auto") == "cuda"

    def test_auto_falls_back_to_cpu(self, monkeypatch):
        self._patch_gpus(monkeypatch, 0)
        assert hardware.resolve_device("auto") == "cpu"

    def test_explicit_cuda_without_a_gpu_does_not_crash(self, monkeypatch):
        self._patch_gpus(monkeypatch, 0)
        assert hardware.resolve_device("cuda") == "cpu"

    def test_explicit_cpu_is_honoured_on_a_gpu_box(self, monkeypatch):
        self._patch_gpus(monkeypatch, 1)
        assert hardware.resolve_device("cpu") == "cpu"

    def test_compute_type_matches_the_device(self):
        assert hardware.resolve_compute_type("auto", "cuda") == "float16"
        assert hardware.resolve_compute_type("auto", "cpu") == "int8"
        assert hardware.resolve_compute_type("int8_float16", "cuda") == "int8_float16"

    def test_model_size_matches_the_device(self):
        assert hardware.resolve_whisper_model("auto", "cuda") == "large-v3"
        assert hardware.resolve_whisper_model("auto", "cpu") == "base"
        assert hardware.resolve_whisper_model("small", "cuda") == "small"

    def test_config_exposes_resolved_values(self, monkeypatch):
        self._patch_gpus(monkeypatch, 1)
        config = Config(device="auto", whisper_model="auto", whisper_compute="auto")
        assert config.resolved_device == "cuda"
        assert config.resolved_whisper_model == "large-v3"
        assert config.resolved_whisper_compute == "float16"


def test_script_length_estimate():
    script = stamp_length(RecapScript(level=RecapLevel.SHORT, hook="a b c", body=["d e f g", "h i"]))
    assert script.estimated_words == 9
    assert script.estimated_minutes == pytest.approx(0.1, abs=0.05)
