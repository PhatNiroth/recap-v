"""Generate a synthetic test movie: coloured scenes plus a subtitle track telling a small story.

Used to exercise the pipeline end to end without needing a real (copyrighted) film.

    python scripts/make_sample.py samples/
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

SCENES = [
    ("1a2b4c", "CITY GATE", 24, [
        "John: Ten years. Nothing here has changed.",
        "Driver: You picked a bad week to come back to this city.",
        "John: I go where my family needs me.",
    ]),
    ("5a1010", "HOSPITAL", 30, [
        "Doctor: Your father was in a car accident last night.",
        "John: How bad is it?",
        "Doctor: He is stable. But the brakes on his car had been cut.",
        "John: Cut? Someone did this to him?",
    ]),
    ("2f4f2f", "MARKET", 18, [
        "Vendor: Two kilos of rice, please.",
        "John: Keep the change.",
    ]),
    ("101040", "SARAH'S APARTMENT", 34, [
        "Sarah: I did not think you would come back.",
        "John: My father is in a hospital bed. Someone tried to kill him.",
        "Sarah: Then stop asking questions and leave this city tonight.",
        "John: Why are you afraid, Sarah? Who are you protecting?",
    ]),
    ("402020", "WAREHOUSE", 36, [
        "Sarah: David owns half this city now.",
        "John: David? My father's own partner?",
        "Sarah: Your father found out David was stealing from the company.",
        "John: So David silenced him.",
    ]),
    ("603010", "OFFICE TOWER", 32, [
        "David: You should have stayed away, John.",
        "John: You tried to kill my father.",
        "David: I offered him money. He chose to be honest. That was his mistake.",
        "John: I recorded every word you just said.",
    ]),
    ("204060", "COURTHOUSE", 28, [
        "Judge: The recording is admitted as evidence.",
        "David: This proves nothing!",
        "Sarah: I will testify. I helped him hide the money.",
    ]),
    ("306030", "HOSPITAL ROOM", 22, [
        "Father: You came home.",
        "John: David is in prison. The company is yours again.",
        "Father: I am proud of you, son.",
    ]),
]


def timestamp(seconds: float) -> str:
    ms = int(round(seconds * 1000))
    h, ms = divmod(ms, 3_600_000)
    m, ms = divmod(ms, 60_000)
    s, ms = divmod(ms, 1000)
    return f"{h:02d}:{m:02d}:{s:02d},{ms:03d}"


def build(out_dir: Path) -> tuple[Path, Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    video = out_dir / "demo_movie.mp4"
    subtitles = out_dir / "demo_movie.srt"
    parts_dir = out_dir / ".parts"
    parts_dir.mkdir(exist_ok=True)

    srt_blocks: list[str] = []
    concat_lines: list[str] = []
    clock = 0.0
    counter = 1

    for i, (colour, label, duration, lines) in enumerate(SCENES, start=1):
        part = parts_dir / f"scene_{i:02d}.mp4"
        # A moving box gives PySceneDetect real content change inside the scene,
        # while the colour change between scenes gives it a hard cut.
        filters = (
            f"color=c=0x{colour}:s=640x360:d={duration}:r=12,"
            f"drawbox=x='mod(t*80\\,600)':y=140:w=60:h=60:color=white@0.9:t=fill,"
            f"drawtext=text='{label}':fontcolor=white:fontsize=28:x=20:y=20"
        )
        subprocess.run(
            ["ffmpeg", "-y", "-loglevel", "error", "-f", "lavfi", "-i", filters,
             "-f", "lavfi", "-i", f"anullsrc=r=16000:cl=mono:d={duration}",
             "-shortest", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-c:a", "aac", str(part)],
            check=True,
        )
        concat_lines.append(f"file '{part.resolve()}'")

        gap = duration / (len(lines) + 1)
        for n, line in enumerate(lines):
            start = clock + gap * n + 1.0
            end = min(start + gap * 0.85, clock + duration - 0.2)
            srt_blocks.append(f"{counter}\n{timestamp(start)} --> {timestamp(end)}\n{line}\n")
            counter += 1
        clock += duration

    listing = parts_dir / "concat.txt"
    listing.write_text("\n".join(concat_lines), encoding="utf-8")
    subprocess.run(
        ["ffmpeg", "-y", "-loglevel", "error", "-f", "concat", "-safe", "0",
         "-i", str(listing), "-c", "copy", str(video)],
        check=True,
    )
    subtitles.write_text("\n".join(srt_blocks), encoding="utf-8")

    for leftover in parts_dir.iterdir():
        leftover.unlink()
    parts_dir.rmdir()
    return video, subtitles


if __name__ == "__main__":
    target = Path(sys.argv[1] if len(sys.argv) > 1 else "samples")
    v, s = build(target)
    print(f"wrote {v} ({sum(d for _, _, d, _ in SCENES)}s) and {s}")
