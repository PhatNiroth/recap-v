# Roadmap — what is left to build

Phase 1 (story analyzer) is built and tested. This file covers everything that is not, in the order
it should be tackled. Written for continuing on the RTX 3070 PC.

Sizing is relative: **S** ≈ a day, **M** ≈ 2-4 days, **L** ≈ 1-2 weeks, for one developer.

---

## Step 0 — Move to the PC and prove the unproven (do this first)

Nothing here is new code. Two things were never executed on the laptop, and both must work before
building anything on top of them.

### 0.1 Environment (S)

```bash
git clone <repo> && cd recap-movice          # or copy the folder
python3 -m venv .venv                         # plain venv works on most boxes
.venv/bin/pip install -r requirements.txt
.venv/bin/python -m pytest tests/ -q          # expect 82 passed
```

Then the GPU stack:

```bash
nvidia-smi                                    # driver visible?
.venv/bin/python -c "import ctranslate2; print(ctranslate2.get_cuda_device_count())"
```

If that prints `0` while `nvidia-smi` works, install the CUDA runtime libs — see the
**CUDA runtime libraries** section of the README. This is the most likely first-hour blocker.

```bash
ollama serve
ollama pull qwen2.5:7b
ollama pull llava:7b                          # only if using --vision
```

### 0.2 Verify the GPU path actually runs (S)

```bash
.venv/bin/python -m recap.cli analyze samples/demo_movie.mp4 --language en
```

The startup line must read `CUDA (1 device) (float16)`. If it says `CPU`, stop and fix 0.1.

What to watch for, since none of this has ever executed:
- `float16` + `BatchedInferencePipeline` loading without error
- transcript segments coming back at utterance length (~1-8 s), **not** 30 s blocks — if they are 30 s,
  the `without_timestamps=False` fix regressed and every scene's dialogue will be misattributed
- VRAM returning to idle between `TRANSCRIBING` and `SCENE_ANALYSIS` (watch `nvidia-smi -l 1`)

### 0.3 Quality gate — the real Phase 1 exit criterion (M)

This is §21 of the brief and it is a **go/no-go for Phase 3**. Building TTS and video on top of bad
story understanding just produces polished nonsense faster.

Take 5-10 films you have the rights to, ideally with subtitles, spread across genres and runtimes.
For each:

```bash
.venv/bin/python -m recap.cli analyze film.mp4 --srt film.srt --level standard
.venv/bin/python -m recap.cli show film.mp4 --section recap
```

Then hand the generated recap — and nothing else — to someone who has not seen the film, and ask:

1. Who is the protagonist and what do they want?
2. Who or what opposes them?
3. What event changes the direction of the story?
4. How does it end?
5. Name one thing that is definitely *wrong* or invented.

**Pass:** 4/5 correct on questions 1-4 and nothing fabricated on Q5, for at least 7 of 10 films.

Log per film: scene count, characters found vs actual, wall-clock, and every hallucination. Where it
fails, the fix is almost always in `recap/analyst/llm.py` prompts or in `min_scene_seconds` /
`scene_threshold`, not in new features. Iterate here until the gate passes.

### 0.4 Tune for real runtimes (S)

A 2-hour film is ~200+ scenes, so `SCENE_ANALYSIS` is ~200 sequential Ollama calls. Measure one full
film end to end. If it is unacceptably slow:

- raise `min_scene_seconds` (fewer, longer scenes = fewer calls)
- lower `max_scenes_analyzed` (default 400)
- batch several low-importance scenes into one prompt (new work, M)
- keep `num_ctx` at 8192 — raising it costs VRAM and rarely helps per-scene analysis

---

## Phase 2 remainder — script quality and language (M)

Script generation exists (`write_script`: hook → intro → characters → body → climax → ending →
final explanation, with `--level` targeting 5/10/20 min). What is missing:

**2.1 Length enforcement (S).** `estimated_words / 150 wpm` is recorded but never enforced. A "10
minute" script can come back at 4 minutes. Add a retry loop: if the estimate is outside ±20% of
target, re-prompt with the measured delta ("this draft is 620 words, expand to ~1500"). Cap retries.

**2.2 Translation for narration (M).** Your differentiator. Keep the analysis in English (models
reason better) and translate only the final script:

```
English story  →  English script  →  Khmer script  →  Khmer voice
```

Add a `SCRIPT_TRANSLATION` stage plus `Analyst.translate_script(script, lang)`. Translate section by
section so structure survives. Store as `recap_script.<lang>.json` so the English original is kept
for review. `qwen2.5:7b` handles Chinese well; **Khmer output quality needs checking against a native
speaker before you trust it** — if the local model is weak, this is the one place a cloud translation
API is worth the dependency.

---

## Phase 3 — Voice and video (L)

This is the largest chunk. It maps onto the existing stage machinery: add stages to `Stage`,
`STAGE_ORDER` and the `steps` list in `_run_stages`, and each writes its artifact under
`workspace/<movie-id>/`. Read the *Cache-invalidation trap* note in `CLAUDE.md` first — every new
config flag that changes a stage's output needs explicit invalidation.

```
SCRIPT_TRANSLATION  →  VOICE_GENERATION  →  CLIP_SELECTION  →  SUBTITLE_GENERATION  →  VIDEO_RENDERING
```

### 3.1 VOICE_GENERATION (M)

One audio file per script section, so timing is known per beat before any video work.
Output: `voice/section_XX.wav` + `voice_timing.json` (section → duration, offset).

TTS options — evaluate, do not assume:

| Engine | Languages | Notes |
|---|---|---|
| Piper | en, zh, many | CPU, fast, small; safest default |
| Kokoro-82M | en, zh | Very good quality for its size |
| XTTS-v2 | 17 langs, **no Khmer** | Voice cloning, ~4 GB VRAM |
| MMS-TTS (`facebook/mms-tts-khm`) | **Khmer** | Local, small; robotic but intelligible |
| Google / Azure Cloud TTS | `km-KH` available | Best Khmer quality; external dependency + cost |

**Khmer TTS is the single biggest technical risk in this phase.** Prototype it in isolation, in a
day, before committing to the rest of Phase 3 — generate one paragraph and have a native speaker
judge it. If no local option is acceptable, decide early whether a cloud API is allowed.

VRAM: a GPU TTS model plus `qwen2.5:7b` will not co-fit in 8 GB. Voice runs after all text
generation, so free the LLM first — same discipline as the vision pass (`keep_alive: 0`).

### 3.2 CLIP_SELECTION (M)

The interesting problem: narration duration per beat drives how much footage to show.

- Source timecodes already exist — `events.json` has `start`/`end` per kept scene.
- Match each script section to its events, then fill the section's narration duration with clips.
- Narration longer than available footage → extend with slow-motion, a held frame with slow zoom, or
  reuse a related scene. Narration shorter → trim to the most important sub-range.
- Cap any single continuous clip (e.g. ≤10 s) and log total source footage used — you need this
  number for the rights question below.

Output `clips.json`: ordered list of `{source_start, source_end, target_start, duration, effect}`.

### 3.3 SUBTITLE_GENERATION (S)

Generate from narration timing, not from the movie's own subtitles. Split at punctuation, ≤2 lines,
≤42 chars per line, min 1.2 s per cue.

**Khmer needs ASS, not SRT**, plus a font with Khmer glyphs (Noto Sans Khmer) — libass does the
shaping. Khmer has no spaces between words, so naive character-count line breaking will split words;
break on syllable clusters or use a Khmer word segmenter.

### 3.4 VIDEO_RENDERING (M)

FFmpeg assembly. Build the filter graph in one pass where possible rather than re-encoding per step.

- concat clips per `clips.json`
- audio mix: narration 0 dB, original audio ducked to −20 dB or muted, music bed −18 dB
- burn subtitles (`ass` filter) or keep them as a soft track
- transitions: cross-fade between clips
- output presets: 1080p 16:9 for YouTube, 1080×1920 9:16 for Shorts/TikTok

Add `recap.cli render <movie>` so rendering can be re-run without re-analysing.

---

## Phase 4 — Platform (L)

Only worth starting once Phase 3 produces videos you would actually publish. The CLI is a perfectly
good interface until then.

**4.1 FastAPI + worker (M).** The pipeline is already shaped for this: a Celery/RQ task calls
`Pipeline.run()` and the existing `state.json` is the progress feed. Endpoints: upload, start,
poll status, fetch artifacts, edit an artifact, re-render, download.

**4.2 PostgreSQL (M).** Move the JSON artifacts into the tables from §16 of the brief. The mapping is
already one-to-one: `movies` ← `movie.json`, `scenes` ← `scenes.json` + `scene_analysis.json`,
`characters`, `events`, `story_chapters` ← `story.json`, `recap_scripts`, `recap_audio`,
`recap_videos`. Keep writing files as well at first — they are how you debug.

**4.3 React + Tailwind (L).** Upload form, progress view driven by the stage list, and the admin
dashboard from §18: scene table, character list, transcript, script, video preview. The
**edit-then-regenerate** loop matters most — every artifact is already hand-editable JSON, so expose
that and wire it to `--from <STAGE>`.

**4.4 Accounts, credits, history, templates, multiple voices (L).** Standard product work; nothing
architecturally novel. Defer until someone is actually using it.

---

## Cross-cutting

### Copyright — decide before Phase 3, not after

Phase 1 only ever produced text about a film. **Phase 3 produces a video containing the film's
footage**, which is a different legal question, and §13 of the brief is where that starts. Before
building the renderer, settle:

- which content you have the right to redistribute (your own, licensed, public domain, or
  rights-holder-authorised)
- whether the product is for authorised content only, and how that is enforced at upload
- store a rights attestation per upload; log total source footage used per output

Building the pipeline for content you control is fine. Publishing recaps of commercial films is a
business/legal decision that constrains the product, so make it deliberately.

### Reliability for long jobs

A feature film is hours of processing. Resumability already exists per stage; what is missing is
**within-stage** resume for the ~200-call `SCENE_ANALYSIS` (it saves every 5 scenes, so a crash loses
up to 5 — acceptable) and a retry/backoff around Ollama calls for transient failures.

### Testing new stages

Follow the existing pattern: tests run with `--provider extractive` so they need no model, no GPU and
no network. For TTS and rendering, fake the engine and assert on the artifacts and the FFmpeg command
built — do not put real model inference in the test suite. Where a fix is subtle (VRAM lifetime, cache
invalidation), **verify the test fails against the unfixed code**; two tests in this repo were written
that way after a first attempt passed against the bug.

---

## Suggested order

1. **Step 0** — environment, GPU verification, quality gate. Blocks everything.
2. **2.1** length enforcement — cheap, immediately improves output.
3. **Khmer TTS spike** — one day, isolated. It de-risks or reshapes all of Phase 3.
4. **2.2** translation, then **3.1–3.4** voice and video.
5. **Phase 4** platform, once there is something worth a UI.

The single most valuable next action is 0.3, the quality gate. Everything downstream multiplies
whatever the story engine produces — including its mistakes.
