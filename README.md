# AI Movie Recap — Phase 1: Story Analyzer

Give it a movie, get back a structured understanding of the story: who the characters are, what the
conflict is, which events actually matter, and how it ends — plus a narration script sized to a
target runtime.

This is **Phase 1** of the larger plan. It stops at the written recap. No TTS, no video rendering.
The success criterion is the one from the project brief:

> Can someone who has never watched the movie understand the main characters, conflict, major
> turning points, and ending from the generated recap?

## Install

```bash
python3 -m virtualenv .venv          # or: python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
```

Requires `ffmpeg` and `ffprobe` on PATH. CUDA is picked up automatically when present - see
[GPU](#gpu).

For real story understanding you also need a local LLM via [Ollama](https://ollama.com):

```bash
ollama serve
ollama pull qwen2.5:7b     # text reasoning
ollama pull llava:7b       # optional, only with --vision
```

## GPU

The pipeline detects CUDA and uses it automatically. On an RTX 3070 (8 GB) the defaults are already
the right ones:

```bash
.venv/bin/python -m recap.cli analyze movie.mp4          # whisper large-v3, float16, batched
```

| Setting | `auto` on CUDA | `auto` on CPU |
|---|---|---|
| `--device` | `cuda` | `cpu` |
| `--whisper-model` | `large-v3` | `base` |
| compute type | `float16` | `int8` |
| batched inference | on (`--batch-size 8`) | off |

`--device cuda` on a machine with no visible GPU warns and falls back to CPU rather than failing.
Override anything explicitly: `--device cpu`, `--whisper-model medium`, `--batch-size 16`.

**8 GB VRAM is the real constraint**, because three models want it:

| Model | Approx. VRAM |
|---|---|
| `whisper large-v3` (float16) | ~4.7 GB |
| `qwen2.5:7b` (Q4) | ~5 GB |
| `llava:7b` (Q4) | ~5.5 GB |

No two of those fit together, so the pipeline is arranged to hold only one at a time:

- Whisper is **explicitly freed** the moment transcription ends, instead of waiting for the garbage
  collector, so its VRAM is back before the first LLM call.
- Vision runs as its **own pass over every scene** (`VISION_ANALYSIS`) before any text call. Asking
  for a frame description and a scene analysis per scene would make Ollama evict and reload a
  ~5 GB model on every one of ~200 scenes.
- When that pass ends the vision model is **explicitly unloaded** (`keep_alive: 0`). Ollama would
  otherwise hold it for five idle minutes and partly offload the text model to CPU.

If you hit OOM anyway, drop to `--whisper-model medium` or `--model qwen2.5:3b`, or point at another
box with `RECAP_OLLAMA_HOST=http://gpu-host:11434`.

### CUDA runtime libraries

CTranslate2 (what faster-whisper runs on) needs cuBLAS and cuDNN 9 at runtime. If the GPU is visible
to `nvidia-smi` but a run dies with `Could not load libcudnn_ops.so` or `libcublas.so`, install them
into the venv and put them on the loader path:

```bash
.venv/bin/pip install nvidia-cublas-cu12 "nvidia-cudnn-cu12>=9,<10"
export LD_LIBRARY_PATH=$(dirname $(find .venv -name 'libcudnn_ops*.so*' | head -1)):\
$(dirname $(find .venv -name 'libcublas.so*' | head -1)):$LD_LIBRARY_PATH
```

Check what the pipeline actually sees before a long run — it prints the resolved device on startup:

```
Transcribing with whisper large-v3 on CUDA (1 device) (float16)
```

If that line says `CPU` on a machine with a 3070, the GPU is not visible to CTranslate2 and every
stage will be far slower; fix that before analysing a feature-length film.

## Use

```bash
# Full run against a movie with its own subtitles (skips transcription — much faster)
.venv/bin/python -m recap.cli analyze movie.mp4 --srt movie.srt --level standard

# Transcribe the audio instead (GPU defaults: large-v3, float16, batched)
.venv/bin/python -m recap.cli analyze movie.mp4 --language en

# With frame-level vision analysis as well
.venv/bin/python -m recap.cli analyze movie.mp4 --language en --vision

# No LLM available — deterministic fallback, useful for smoke-testing the plumbing
.venv/bin/python -m recap.cli analyze movie.mp4 --srt movie.srt --provider extractive
```

Inspect the results:

```bash
.venv/bin/python -m recap.cli list
.venv/bin/python -m recap.cli status movie.mp4
.venv/bin/python -m recap.cli show movie.mp4 --section scenes
.venv/bin/python -m recap.cli show movie.mp4 --section characters
.venv/bin/python -m recap.cli show movie.mp4 --section events
```

### Try it without a movie

```bash
python3 scripts/make_sample.py samples/
.venv/bin/python -m recap.cli analyze samples/demo_movie.mp4 --srt samples/demo_movie.srt
```

## Recap levels

`--level` controls how aggressively scenes are discarded. This is the knob that separates a recap
from a transcript.

| Level | Target | Keeps scenes scoring | Share of scenes |
|---|---|---|---|
| `short` | 5 min | 8+ | ~15% |
| `standard` | 10 min | 6+ | ~30% |
| `detailed` | 20 min | 4+ | ~55% |
| `full` | — | 1+ | 100% |

## Pipeline

Each stage writes to disk before the next one starts, so a rerun resumes instead of repeating work.
`--from SCENE_ANALYSIS` forces a stage and everything after it to run again — useful after swapping
models or hand-editing an earlier artifact.

```
INGEST            ffprobe: duration, resolution, audio presence
EXTRACTING        ffmpeg  → 16 kHz mono WAV
TRANSCRIBING      faster-whisper (or an imported .srt) → timed dialogue
SCENE_DETECTION   PySceneDetect content cuts, merged up to scene length
FRAME_EXTRACTION  representative frames per scene   (only with --vision)
VISION_ANALYSIS   one pass over all frames with the vision model  (only with --vision)
SCENE_ANALYSIS    per scene: location, characters, action, emotion, importance 1-10
CHARACTER_ANALYSIS aliases merged, roles assigned, appearances tracked
EVENT_SELECTION   drop the filler, keep the plot
STORY_GENERATION  scenes → chapters → story → narration script
```

### Why it is hierarchical

A two-hour film is ~200 scenes and ~20,000 words of dialogue — far past what one prompt can hold,
and `llm("summarize this movie")` produces mush regardless. So the story is built bottom-up:

```
scenes → scene summaries → dramatic beats → chapter prose → whole story → script
```

Every level is small enough to reason about properly, and every level is saved as JSON you can read
and correct.

Scenes are assigned to beats (`BEGINNING`, `FIRST CONFLICT`, `MAJOR TURNING POINT`, `ESCALATION`,
`CLIMAX`, `ENDING`) by where they fall in the runtime. That is a prior about how films are
structured, not a measurement — it gives the chapter summaries a useful frame, and short films
collapse to fewer beats automatically.

## Output

```
workspace/<movie-id>/
├── movie.json           metadata
├── state.json           stage progress; makes runs resumable
├── audio/audio.wav
├── frames/scene_0001/   only with --vision
├── transcript.json
├── scenes.json          cut boundaries
├── vision_notes.json    what the vision model saw   (only with --vision)
├── scene_analysis.json  the per-scene understanding
├── characters.json
├── events.json          what survived the importance filter
├── story.json           core, conflict, chapters, ending
├── recap_script.json    hook → introduction → body → climax → ending
└── recap.md             all of the above, readable
```

Adding or removing `--vision` between runs re-runs the frame, vision and scene stages
automatically; everything earlier stays cached.

Every file is editable. Fix a wrong character name in `characters.json`, then:

```bash
.venv/bin/python -m recap.cli rebuild movie.mp4                     # re-render recap.md
.venv/bin/python -m recap.cli analyze movie.mp4 --from STORY_GENERATION   # rebuild the story on top
```

## Reasoning backends

`--provider ollama` (default) does the real work: an LLM reads each scene's dialogue and rates its
importance, then writes the chapters, the story and the script.

`--provider extractive` needs no model at all. It scores importance with keyword and dialogue-density
heuristics and stitches summaries out of dialogue lines. It exists to test the pipeline and as a
per-call fallback when an LLM request fails mid-run — **its prose is placeholder-grade and is not
what the system is meant to produce.**

## Testing

```bash
.venv/bin/python -m pytest tests/ -q
```

`tests/test_pipeline.py` runs the whole pipeline against the generated sample movie.

## Not built yet

Phase 2 adds level-targeted script refinement; Phase 3 adds TTS, clip selection and FFmpeg
rendering; Phase 4 adds the FastAPI + React platform, accounts and export. The stage list, the
resumable state file and the JSON artifacts are shaped so those can be added without rework — a
worker calls `Pipeline.run()` and reports `state.json`.

## Copyright

Analysing a film you have the rights to is one thing; redistributing its footage is another. Phase 3
produces video containing source clips — settle the rights question before you get there.
