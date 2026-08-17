from __future__ import annotations

import json
import logging
import subprocess
from pathlib import Path

from ..models import MovieMeta, Scene
from ..workspace import Workspace, movie_id_for

log = logging.getLogger(__name__)


class MediaError(RuntimeError):
    pass


def _run(cmd: list[str]) -> subprocess.CompletedProcess[str]:
    proc = subprocess.run(cmd, capture_output=True, text=True)
    if proc.returncode != 0:
        raise MediaError(f"{cmd[0]} failed: {proc.stderr.strip()[-400:]}")
    return proc


def probe(path: Path, title: str | None = None) -> MovieMeta:
    if not path.exists():
        raise MediaError(f"no such file: {path}")
    proc = _run(["ffprobe", "-v", "error", "-print_format", "json", "-show_format", "-show_streams", str(path)])
    data = json.loads(proc.stdout)

    video = next((s for s in data["streams"] if s["codec_type"] == "video"), None)
    if video is None:
        raise MediaError(f"{path.name} has no video stream")
    has_audio = any(s["codec_type"] == "audio" for s in data["streams"])

    num, _, den = video.get("r_frame_rate", "0/1").partition("/")
    fps = float(num) / float(den) if den and float(den) else 0.0

    return MovieMeta(
        id=movie_id_for(path),
        title=title or path.stem.replace("_", " ").replace("-", " ").title(),
        source_path=str(path.resolve()),
        duration=float(data["format"].get("duration", 0.0)),
        width=int(video.get("width", 0)),
        height=int(video.get("height", 0)),
        fps=round(fps, 3),
        has_audio=has_audio,
    )


def extract_audio(source: Path, target: Path) -> Path:
    """16 kHz mono WAV - what Whisper wants, and small enough to keep around."""
    target.parent.mkdir(parents=True, exist_ok=True)
    _run(
        [
            "ffmpeg", "-y", "-loglevel", "error",
            "-i", str(source),
            "-vn", "-ac", "1", "-ar", "16000", "-c:a", "pcm_s16le",
            str(target),
        ]
    )
    return target


def detect_scenes(source: Path, *, threshold: float, min_seconds: float, duration: float) -> list[Scene]:
    from scenedetect import ContentDetector, SceneManager, open_video

    logging.getLogger("pyscenedetect").setLevel(logging.WARNING)
    video = open_video(str(source))
    manager = SceneManager()
    manager.add_detector(ContentDetector(threshold=threshold))
    manager.detect_scenes(video, show_progress=False)
    cuts = [(_seconds(s), _seconds(e)) for s, e in manager.get_scene_list()]

    if not cuts:
        log.info("no cuts detected; splitting on a fixed interval instead")
        step = max(min_seconds, 30.0)
        cuts = [(t, min(t + step, duration)) for t in _frange(0.0, duration, step)]

    return _merge_short(cuts, min_seconds)


def _seconds(timecode) -> float:
    """PySceneDetect 0.7 exposes `.seconds`; 0.6 only has get_seconds()."""
    value = getattr(timecode, "seconds", None)
    return float(value) if value is not None else float(timecode.get_seconds())


def _frange(start: float, stop: float, step: float) -> list[float]:
    out, t = [], start
    while t < stop - 0.5:
        out.append(t)
        t += step
    return out or [0.0]


def _merge_short(cuts: list[tuple[float, float]], min_seconds: float) -> list[Scene]:
    """Shot-level cuts are too granular for story analysis; glue them into scene-length units."""
    merged: list[list[float]] = []
    for start, end in cuts:
        if merged and (merged[-1][1] - merged[-1][0]) < min_seconds:
            merged[-1][1] = end
        else:
            merged.append([start, end])
    if len(merged) > 1 and (merged[-1][1] - merged[-1][0]) < min_seconds / 2:
        merged[-2][1] = merged[-1][1]
        merged.pop()
    return [Scene(index=i + 1, start=round(s, 3), end=round(e, 3)) for i, (s, e) in enumerate(merged)]


def extract_frames(source: Path, scenes: list[Scene], workspace: Workspace, per_scene: int) -> None:
    """Sample frames evenly inside each scene, skipping the cut boundaries."""
    for scene in scenes:
        out_dir = workspace.frames_dir(scene.index)
        paths: list[str] = []
        span = scene.duration
        for n in range(per_scene):
            offset = span * (n + 1) / (per_scene + 1)
            target = out_dir / f"frame_{n + 1:02d}.jpg"
            try:
                _run(
                    [
                        "ffmpeg", "-y", "-loglevel", "error",
                        "-ss", f"{scene.start + offset:.3f}",
                        "-i", str(source),
                        "-frames:v", "1", "-q:v", "4", "-vf", "scale=640:-2",
                        str(target),
                    ]
                )
            except MediaError as exc:
                log.warning("frame grab failed for scene %d: %s", scene.index, exc)
                continue
            if target.exists():
                paths.append(str(target))
        scene.frames = paths
