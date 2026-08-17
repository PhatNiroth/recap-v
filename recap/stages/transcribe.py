from __future__ import annotations

import logging
from pathlib import Path
from typing import Optional

from ..models import Transcript, TranscriptSegment

log = logging.getLogger(__name__)


def from_srt(path: Path) -> Transcript:
    import srt

    subs = list(srt.parse(path.read_text(encoding="utf-8", errors="replace")))
    segments = [
        TranscriptSegment(
            index=i,
            start=sub.start.total_seconds(),
            end=sub.end.total_seconds(),
            text=_clean(sub.content),
        )
        for i, sub in enumerate(subs)
    ]
    return Transcript(source=f"srt:{path.name}", segments=[s for s in segments if s.text])


def from_audio(
    audio: Path,
    *,
    model_size: str,
    compute_type: str,
    language: Optional[str],
    device: str = "cpu",
    batch_size: int = 8,
    on_progress=None,
) -> Transcript:
    import gc

    from faster_whisper import WhisperModel

    log.info("loading whisper %s on %s (%s)", model_size, device, compute_type)
    model = WhisperModel(model_size, device=device, compute_type=compute_type)
    options = {
        "language": language,
        "vad_filter": True,
        "vad_parameters": {"min_silence_duration_ms": 500},
        "beam_size": 5,
    }

    engine = iterator = info = None
    try:
        engine = _batched(model, device)
        iterator, info = (
            # without_timestamps defaults to True on the batched path, which emits one
            # segment per 30 s VAD chunk. Scenes are ~12 s, and dialogue is assigned to a
            # scene by segment midpoint, so a 30 s block lands wholly in the wrong scene.
            engine.transcribe(str(audio), batch_size=batch_size, without_timestamps=False, **options)
            if engine is not None
            else model.transcribe(str(audio), **options)
        )

        segments: list[TranscriptSegment] = []
        for i, seg in enumerate(iterator):
            text = _clean(seg.text)
            if text:
                segments.append(TranscriptSegment(index=i, start=seg.start, end=seg.end, text=text))
            if on_progress and i % 20 == 0:
                on_progress(seg.end, info.duration)
        if on_progress:
            on_progress(info.duration, info.duration)
        language_detected = info.language
    finally:
        # The LLM stages load next and compete for the same VRAM, so let go of it now
        # rather than waiting for the interpreter to collect the model. The batched
        # pipeline and the segment generator both hold the model alive, so dropping
        # only `model` here would free nothing.
        del engine, iterator, info, model
        gc.collect()

    return Transcript(language=language_detected, source=f"whisper:{model_size}", segments=segments)


def _batched(model, device: str):
    """Batched inference is a large GPU speedup and pointless overhead on CPU."""
    if device != "cuda":
        return None
    try:
        from faster_whisper import BatchedInferencePipeline

        return BatchedInferencePipeline(model=model)
    except Exception as exc:
        log.warning("batched inference unavailable (%s); falling back to sequential", exc)
        return None


def _clean(text: str) -> str:
    import re

    text = re.sub(r"<[^>]+>", "", text)  # SRT styling tags
    text = re.sub(r"\s+", " ", text)
    return text.strip(" -").strip()
