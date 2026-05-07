"""Review gate UI.

Blocking prompts at critical pipeline steps. Uses rich for formatting.
Opens files/directories in the system viewer (Finder on macOS, xdg-open on Linux).
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path
from typing import Literal, Optional

from rich.console import Console
from rich.panel import Panel
from rich.table import Table
from rich import box

console = Console()

ReviewChoice = Literal["approve", "retry", "edit", "select", "quit"]


def _open_in_viewer(path: Path) -> None:
    """Non-blocking: open a file or directory in the system viewer."""
    try:
        if sys.platform == "darwin":
            subprocess.Popen(["open", str(path)])
        elif sys.platform.startswith("linux"):
            subprocess.Popen(["xdg-open", str(path)])
        elif sys.platform == "win32":
            subprocess.Popen(["explorer", str(path)])
    except Exception:
        pass  # Never block the pipeline on viewer errors


def _print_file_list(paths: list[Path], max_show: int = 20) -> None:
    table = Table(box=box.SIMPLE, show_header=False, padding=(0, 1))
    table.add_column("", style="dim")
    table.add_column("file", style="cyan")
    for i, p in enumerate(paths[:max_show], 1):
        table.add_row(f"{i:>3}.", p.name)
    if len(paths) > max_show:
        table.add_row("", f"… and {len(paths) - max_show} more")
    console.print(table)


def review_gate(
    title: str,
    summary: str,
    paths: list[Path],
    allow_edit: bool = False,
    allow_select: bool = False,
    open_path: Optional[Path] = None,
) -> ReviewChoice:
    """Show a review gate panel and return the user's choice.

    Args:
        title: Gate heading, e.g. "Review Gate 1: Character Design"
        summary: One-sentence description of what to review.
        paths: Files produced at this step (displayed in a list).
        allow_edit: If True, offer an 'edit' option (for training set curation).
        open_path: File or directory to open in system viewer. Defaults to
            the parent dir of the first path.
    """
    console.print()
    console.print(f"[bold]{title}[/bold]  [dim]{summary}[/dim]")

    if paths:
        _print_file_list(paths)

    view_target = open_path or (paths[0].parent if paths else None)
    if view_target:
        console.print(f"[dim]Opening in viewer: {view_target}[/dim]")
        _open_in_viewer(view_target)

    options: dict[str, ReviewChoice] = {"a": "approve", "r": "retry", "q": "quit"}
    if allow_edit:
        options["e"] = "edit"
    if allow_select:
        options["s"] = "select"

    parts = ["[A]pprove", "[r]etry"]
    if allow_select:
        parts.append("[s]elect")
    if allow_edit:
        parts.append("[e]dit")
    parts.append("[q]uit")
    prompt_line = "  ".join(parts) + "  > "

    console.print()
    while True:
        raw = input(prompt_line).strip().lower()
        if raw == "" or raw == "a":
            return "approve"
        if raw in options:
            return options[raw]
        console.print(f"[yellow]Enter one of: {', '.join(options.keys())}[/yellow]")


def prompt_retry_adjustments(current_prompt_fragment: str) -> Optional[str]:
    """Ask the user if they want to adjust anything before retrying.

    Returns the new fragment, or None to keep the original.
    """
    console.print(f"\n[dim]Current character description snippet:[/dim]\n  {current_prompt_fragment}\n")
    console.print(
        "Enter an adjustment (e.g. 'make hair longer, add glasses'), "
        "or press Enter to retry with the same description:"
    )
    raw = input("> ").strip()
    return raw if raw else None


def prompt_select_indices(max_index: int) -> list[int]:
    """Ask which training images to regenerate. Returns validated 1-based indices."""
    console.print(f"\nWhich images to regenerate? Enter numbers 1–{max_index}, space-separated:")
    while True:
        raw = input("> ").strip()
        if not raw:
            continue
        try:
            requested = [int(x) for x in raw.split()]
        except ValueError:
            console.print("[yellow]Enter space-separated numbers, e.g.: 3 7 12[/yellow]")
            continue
        valid = [i for i in requested if 1 <= i <= max_index]
        out_of_range = [i for i in requested if i not in valid]
        if out_of_range:
            console.print(f"[yellow]Ignoring out-of-range: {out_of_range}[/yellow]")
        if valid:
            return valid
        console.print(f"[yellow]Enter numbers between 1 and {max_index}.[/yellow]")


def wait_for_edit_confirmation(training_dir: Path) -> None:
    """Pause while the user edits the training directory manually."""
    console.print(f"\n[bold]Edit mode[/bold] — training directory is open at:")
    console.print(f"  [cyan]{training_dir}[/cyan]")
    console.print(
        "\nAdd, remove, or rename images as needed. "
        "Each image should have a matching .txt caption file.\n"
        "Press [bold]Enter[/bold] when you are done editing."
    )
    _open_in_viewer(training_dir)
    input()


def confirm_training_submission(provider: str, steps: int, num_images: int) -> bool:
    """Final confirmation before submitting a potentially costly training job."""
    console.print()
    console.print(Panel(
        f"[bold]Submit Training Job?[/bold]\n\n"
        f"  Provider: [cyan]{provider}[/cyan]\n"
        f"  Steps:    [cyan]{steps}[/cyan]\n"
        f"  Images:   [cyan]{num_images}[/cyan]\n\n"
        f"Estimated cost: ~$1.85–$2.75 (Replicate) · ~$2.00 (Fal)\n"
        f"Training takes ~20–30 min (Replicate) · ~5–15 min (Fal)",
        expand=False,
    ))
    console.print("\n  [y] Yes, submit    [n] Cancel\n")
    while True:
        raw = input("Submit? ").strip().lower()
        if raw in ("y", "yes"):
            return True
        if raw in ("n", "no", "q"):
            return False
        console.print("[yellow]Enter y or n.[/yellow]")


def review_test_scenes(paths: list[Path]) -> ReviewChoice:
    """Final review gate after test scene generation."""
    return review_gate(
        title="Review Gate 3: Trained LoRA Output",
        summary="Review the test scenes generated with your new character LoRA.",
        paths=paths,
        allow_edit=False,
    )
