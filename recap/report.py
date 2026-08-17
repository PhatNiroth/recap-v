from __future__ import annotations

from .models import Character, Event, MovieMeta, RecapScript, SceneAnalysis, Story


def timestamp(seconds: float) -> str:
    total = int(seconds)
    return f"{total // 3600:02d}:{(total % 3600) // 60:02d}:{total % 60:02d}"


def render(
    meta: MovieMeta,
    story: Story,
    characters: list[Character],
    events: list[Event],
    script: RecapScript,
    analyses: list[SceneAnalysis],
) -> str:
    lines: list[str] = [f"# {meta.title}", ""]
    lines += [
        f"- Runtime: {timestamp(meta.duration)}",
        f"- Scenes analysed: {len(analyses)}",
        f"- Events kept: {len(events)}",
        f"- Characters: {len(characters)}",
        f"- Recap level: {script.level.value} (~{script.estimated_minutes} min, {script.estimated_words} words)",
        "",
        "## Movie Core",
        "",
        story.core or "_not generated_",
        "",
    ]

    if story.logline:
        lines += ["## Logline", "", story.logline, ""]

    lines += ["## Main Characters", ""]
    if characters:
        for c in characters[:10]:
            alias = f" (also: {', '.join(c.aliases)})" if c.aliases else ""
            lines.append(f"- **{c.name}**{alias} — _{c.role}_. {c.description} [{c.appearances} scenes]")
    else:
        lines.append("_no characters identified_")
    lines.append("")

    lines += ["## Main Conflict", "", story.main_conflict or "_not identified_", ""]
    if story.setting:
        lines += ["## Setting", "", story.setting, ""]
    if story.themes:
        lines += ["## Themes", "", ", ".join(story.themes), ""]

    lines += ["## Story", ""]
    for chapter in story.chapters:
        lines += [
            f"### {chapter.beat} — {chapter.title}",
            f"_{timestamp(chapter.start)} – {timestamp(chapter.end)}_",
            "",
            chapter.summary,
            "",
        ]

    lines += ["## Ending", "", story.ending or "_not generated_", ""]

    lines += ["## Key Events", "", "| # | Time | Importance | Event |", "|---|---|---|---|"]
    for e in events:
        lines.append(f"| {e.id} | {timestamp(e.start)} | {e.importance} | {_cell(e.description)} |")
    lines.append("")

    lines += [f"## Narration Script ({script.level.value})", ""]
    for heading, text in [
        ("HOOK", script.hook),
        ("INTRODUCTION", script.introduction),
        ("CHARACTERS", script.characters),
    ]:
        if text:
            lines += [f"**{heading}**", "", text, ""]
    if script.body:
        lines += ["**STORY**", ""]
        lines += [f"{p}\n" for p in script.body]
    for heading, text in [
        ("CLIMAX", script.climax),
        ("ENDING", script.ending),
        ("FINAL EXPLANATION", script.final_explanation),
    ]:
        if text:
            lines += [f"**{heading}**", "", text, ""]

    return "\n".join(lines).rstrip() + "\n"


def render_scene_table(analyses: list[SceneAnalysis]) -> str:
    lines = ["| # | Start | End | Imp | Location | Characters | Action |", "|---|---|---|---|---|---|---|"]
    for a in analyses:
        lines.append(
            f"| {a.index} | {timestamp(a.start)} | {timestamp(a.end)} | {a.importance} | "
            f"{_cell(a.location)} | {_cell(', '.join(a.characters))} | {_cell(a.action)} |"
        )
    return "\n".join(lines)


def _cell(text: str) -> str:
    return text.replace("|", "\\|").replace("\n", " ").strip()
