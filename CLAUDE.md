# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## What this is

Phase 1 of an AI Movie Recap system: given a movie file, produce a structured understanding of its
story (characters, conflict, important events, ending) plus a narration script sized to a target
runtime. It stops at the written recap — no TTS, no video rendering, no web API. Phases 2-4 in the
README are **not built**; `ROADMAP.md` plans them and states the order they should be built in.

Deployment target is a PC with an RTX 3070 (8 GB VRAM). Everything runs locally: faster-whisper for
speech, Ollama for reasoning.

## Commands

```bash
# Setup — plain `python3 -m venv` fails here (no ensurepip); use virtualenv
python3 -m virtualenv .venv
.venv/bin/pip install -r requirements.txt

# Tests (82 of them; no GPU, model, or network needed)
.venv/bin/python -m pytest tests/ -q
.venv/bin/python -m pytest tests/test_pipeline.py::TestPipeline::test_all_stages_complete -q
.venv/bin/python -m pytest tests/ -q -k "VisionCache"

# Regenerate the synthetic test movie (8 scenes + matching .srt, ~224s)
python3 scripts/make_sample.py samples/

# Run
.venv/bin/python -m recap.cli analyze samples/demo_movie.mp4 --srt samples/demo_movie.srt
.venv/bin/python -m recap.cli show samples/demo_movie.mp4 --section scenes
```

No linter or formatter is configured — don't go looking for one.

## Architecture

### Two layers that must stay separate

`recap/llm/` is **transport only** (HTTP to Ollama, JSON extraction, coercion helpers).
`recap/analyst/` is the **reasoning layer** and defines the `Analyst` protocol: `describe_frames`,
`release_vision`, `analyze_scene`, `resolve_characters`, `summarize_chapter`, `build_story`,
`write_script`.

Two implementations:
- `LLMAnalyst` — prompts a model; this is the real path.
- `ExtractiveAnalyst` — deterministic heuristics, no model. Used by every test, and as a **per-call
  fallback** inside `LLMAnalyst` so one malformed JSON response can't kill a 2-hour analysis.

Adding an `Analyst` method means implementing it in **both**. Never make a fake LLM client that
sniffs prompts — that seam was deliberately rejected in favour of this one.

### Hierarchical summarization is the point

Never send a whole movie to one prompt. The chain is:

```
scenes → scene summaries → dramatic beats → chapter prose → whole story → narration script
```

Beat assignment (`stages/story.py:BEAT_BOUNDARIES`) places scenes into BEGINNING / FIRST CONFLICT /
MAJOR TURNING POINT / ESCALATION / CLIMAX / ENDING by *fraction of runtime*. That is a prior about
film structure, not a measurement. `_collapse()` reduces the beat count for short films and must
never return more beats than there are scenes — an empty beat gets dropped downstream, and
`story.ending` reads `chapters[-1]`, so a lost ENDING silently yields the *beginning's* summary.

### Resumable stages

`Pipeline.run()` walks `STAGE_ORDER`, persisting `state.json` after each stage; a rerun skips
completed stages. `--from STAGE` invalidates that stage onward.

Adding a stage means touching three places: the `Stage` enum, `STAGE_ORDER` (progress % derives from
its length), and the `steps` list in `_run_stages`.

**Cache-invalidation trap:** a stage that no-ops based on config still gets marked complete. That
caused a silent bug where `--vision` on an already-analysed movie skipped the cached no-op vision
stages and reported success having done nothing. `PipelineState.vision` now records which mode
produced the cache and invalidates the affected stages on change. Any new config flag that changes a
stage's *output* needs the same treatment, plus a test that reuses one workspace across two runs —
the older vision test used a fresh workspace per case and structurally could not catch it.

### VRAM invariants (8 GB, three models that don't co-fit)

whisper large-v3 float16 ≈4.7 GB, qwen2.5:7b ≈5 GB, llava:7b ≈5.5 GB. The design holds one at a time:

1. `stages/transcribe.py` deletes `engine, iterator, info, model` together in its `finally` — the
   batched pipeline and the segment generator both hold the model alive, so dropping `model` alone
   frees nothing.
2. Vision runs as its own full pass (`VISION_ANALYSIS`) before any text call. Interleaving would make
   Ollama evict and reload a ~5 GB model on every one of ~200 scenes.
3. The vision model is explicitly unloaded (`keep_alive: 0`) when that pass ends.

Don't undo these while "simplifying" — each has a test, and tests 1 and 2 fail without the fix.

### Hardware resolution

`recap/hardware.py` probes CUDA via `ctranslate2.get_cuda_device_count()`. Config exposes
`resolved_device`, `resolved_whisper_model`, `resolved_whisper_compute` — **always use these**, never
the raw `Config` fields, which may hold the literal string `"auto"`.

`auto` → cuda/large-v3/float16/batched on GPU, cpu/base/int8 on CPU. `--device cuda` without a
visible GPU warns and falls back rather than failing.

## Things that will bite you

- **`--srt` skips audio extraction entirely**, so `audio/audio.wav` won't exist on those runs.
- **`ExtractiveAnalyst` prose is placeholder-grade on purpose.** Do not tune its keyword tables
  (`_PLOT_WORDS`) against `samples/demo_movie` — that fixture was authored in-repo, so tuning to it
  overfits and produces a flattering demo that proves nothing. Quality work belongs in the prompts.
- **Batched Whisper needs `without_timestamps=False`.** The default `True` emits one segment per 30 s
  VAD chunk; scenes average ~12 s and dialogue is assigned to a scene by segment *midpoint*, so a 30 s
  block lands wholly in the wrong scene. GPU-only, so no CPU test can catch a regression here.
- **Every artifact in `workspace/<movie-id>/` is meant to be hand-edited**, then `rebuild` (re-render
  `recap.md`) or `analyze --from STORY_GENERATION` (rebuild on top).

## Unverified

- **CUDA paths have never executed** — no GPU on the dev machine. Device selection is tested by
  monkeypatching `hardware.cuda_device_count`, not by real inference.
- **The LLM prompts in `analyst/llm.py` have never run against a live model.** Ollama was not
  installed during development, so every end-to-end run used `--provider extractive`. Whether the
  recaps are actually good is the open question.

## Copyright

Analysing a film is separate from redistributing its footage. Phase 3 would emit video containing
source clips; the rights question needs settling before then.
