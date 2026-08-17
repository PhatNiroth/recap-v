from __future__ import annotations

import logging
from pathlib import Path
from typing import Optional

import typer
from rich.console import Console
from rich.logging import RichHandler
from rich.table import Table

from . import hardware, report
from .config import Config
from .models import RecapLevel, Stage
from .pipeline import Pipeline
from .workspace import Workspace, movie_id_for

app = typer.Typer(add_completion=False, help="AI Movie Recap — Phase 1 story analyzer.")
console = Console()


def _setup_logging(verbose: bool) -> None:
    logging.basicConfig(
        level=logging.DEBUG if verbose else logging.WARNING,
        format="%(message)s",
        handlers=[RichHandler(console=console, show_path=False, show_time=False)],
    )


def _resolve_workspace(workspace_root: Path, movie: str) -> Workspace:
    candidate = Path(movie)
    movie_id = movie_id_for(candidate) if candidate.exists() else movie
    if not (workspace_root / movie_id).exists():
        console.print(f"[red]No analysis found for '{movie}' in {workspace_root}[/red]")
        raise typer.Exit(1)
    return Workspace(workspace_root, movie_id)


@app.command()
def analyze(
    video: Path = typer.Argument(..., exists=True, dir_okay=False, help="Movie file (mp4/mkv/mov)."),
    title: Optional[str] = typer.Option(None, help="Movie title; defaults to the filename."),
    srt: Optional[Path] = typer.Option(None, exists=True, help="Use this subtitle file instead of transcribing."),
    level: RecapLevel = typer.Option(RecapLevel.STANDARD, help="How much of the story to keep."),
    provider: str = typer.Option("ollama", help="Reasoning backend: 'ollama' or 'extractive'."),
    model: str = typer.Option("qwen2.5:7b", help="Ollama text model."),
    vision: bool = typer.Option(False, help="Also analyse sampled frames with a vision model."),
    vision_model: str = typer.Option("llava:7b", help="Ollama vision model."),
    whisper_model: str = typer.Option(
        "auto", help="faster-whisper size: auto/tiny/base/small/medium/large-v3 ('auto' = large-v3 on GPU)."
    ),
    device: str = typer.Option("auto", help="Where Whisper runs: auto/cuda/cpu."),
    batch_size: int = typer.Option(8, help="Whisper batch size on GPU; raise it if VRAM allows."),
    language: Optional[str] = typer.Option(None, help="Force the spoken language, e.g. 'en'."),
    workspace: Path = typer.Option(Path("workspace"), help="Where artifacts are written."),
    from_stage: Optional[Stage] = typer.Option(None, "--from", help="Re-run starting at this stage."),
    verbose: bool = typer.Option(False, "-v", help="Show debug logs."),
) -> None:
    """Analyse a movie and write a structured recap."""
    _setup_logging(verbose)
    config = Config(
        workspace=workspace,
        provider=provider,
        model=model,
        vision=vision,
        vision_model=vision_model,
        whisper_model=whisper_model,
        device=device,
        whisper_batch_size=batch_size,
        language=language,
        srt=srt,
        recap_level=level,
    )

    if srt is None:
        console.print(
            f"[dim]Transcribing with whisper {config.resolved_whisper_model} on "
            f"{hardware.describe(config.resolved_device)} ({config.resolved_whisper_compute})[/dim]"
        )

    seen: set[Stage] = set()

    def on_progress(stage: Stage, message: str) -> None:
        if message == "running" and stage not in seen:
            seen.add(stage)
            console.print(f"[cyan]▸ {stage.value}[/cyan]")
        elif message not in ("running", "done"):
            console.print(f"  [dim]{message}[/dim]")

    pipeline = Pipeline(config, on_progress=on_progress)
    try:
        ws = pipeline.run(video, title=title, force_from=from_stage)
    except Exception as exc:
        console.print(f"[red]Failed: {exc}[/red]")
        raise typer.Exit(1)

    path = _write_report(ws)
    console.print(f"\n[green]Done.[/green] {path}")


@app.command("list")
def list_movies(workspace: Path = typer.Option(Path("workspace"))) -> None:
    """List analysed movies."""
    if not workspace.exists():
        console.print(f"[yellow]{workspace} does not exist yet.[/yellow]")
        return
    table = Table("ID", "Title", "Status", "Progress")
    for directory in sorted(p for p in workspace.iterdir() if p.is_dir()):
        ws = Workspace(workspace, directory.name)
        meta, state = ws.load_meta(), ws.load_state()
        table.add_row(directory.name, meta.title if meta else "-", state.status, f"{state.progress}%")
    console.print(table)


@app.command()
def status(movie: str, workspace: Path = typer.Option(Path("workspace"))) -> None:
    """Show pipeline progress for one movie."""
    ws = _resolve_workspace(workspace, movie)
    state = ws.load_state()
    meta = ws.load_meta()
    console.print(f"[bold]{meta.title if meta else movie}[/bold]")
    console.print(f"Status: {state.status}   Progress: {state.progress}%")
    if state.error:
        console.print(f"[red]Error: {state.error}[/red]")
    for stage in Stage:
        if stage is Stage.COMPLETED:
            continue
        mark = "[green]✓[/green]" if stage in state.completed_stages else "[dim]·[/dim]"
        console.print(f"  {mark} {stage.value}")


@app.command()
def show(
    movie: str,
    section: str = typer.Option("recap", help="recap | story | scenes | characters | events | transcript | script"),
    workspace: Path = typer.Option(Path("workspace")),
) -> None:
    """Print one part of the analysis."""
    ws = _resolve_workspace(workspace, movie)

    if section == "recap":
        path = ws.root / "recap.md"
        console.print(path.read_text(encoding="utf-8") if path.exists() else "[yellow]No recap yet.[/yellow]")
    elif section == "scenes":
        console.print(report.render_scene_table(ws.load_scene_analyses() or []))
    elif section == "characters":
        table = Table("Name", "Role", "Scenes", "Description")
        for c in ws.load_characters() or []:
            table.add_row(c.name, c.role, str(c.appearances), c.description)
        console.print(table)
    elif section == "events":
        table = Table("#", "Time", "Imp", "Event")
        for e in ws.load_events() or []:
            table.add_row(str(e.id), report.timestamp(e.start), str(e.importance), e.description)
        console.print(table)
    elif section == "transcript":
        for s in (ws.load_transcript() or type("T", (), {"segments": []})).segments:
            console.print(f"[dim]{report.timestamp(s.start)}[/dim] {s.text}")
    elif section in ("story", "script"):
        model = ws.load_story() if section == "story" else ws.load_script()
        console.print_json(model.model_dump_json() if model else "{}")
    else:
        console.print(f"[red]Unknown section '{section}'.[/red]")
        raise typer.Exit(1)


@app.command()
def rebuild(movie: str, workspace: Path = typer.Option(Path("workspace"))) -> None:
    """Re-render recap.md from saved JSON, after editing it by hand."""
    ws = _resolve_workspace(workspace, movie)
    console.print(f"[green]Wrote[/green] {_write_report(ws)}")


def _write_report(ws: Workspace) -> Path:
    meta, story, script = ws.load_meta(), ws.load_story(), ws.load_script()
    if meta is None or story is None or script is None:
        console.print("[red]Analysis is incomplete; nothing to render.[/red]")
        raise typer.Exit(1)
    markdown = report.render(
        meta,
        story,
        ws.load_characters() or [],
        ws.load_events() or [],
        script,
        ws.load_scene_analyses() or [],
    )
    return ws.save_report(markdown)


if __name__ == "__main__":
    app()
