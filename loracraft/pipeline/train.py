"""Training pipeline orchestration.

Handles:
  - Submitting the training job (Replicate or Fal)
  - Polling with a live status display
  - Downloading weights to disk
  - Uploading to Runware for inference
  - Updating the character registry
"""

from __future__ import annotations

import time
from pathlib import Path
from typing import Literal, Optional

from rich.console import Console
from rich.live import Live
from rich.spinner import Spinner
from rich.text import Text

from ..clients.storage import LocalStorageClient, RunwareStorageClient
from ..clients.training import make_training_client
from ..config import settings
from ..models import CharacterConfig, TrainingConfig, TrainingJob
from .. import registry as reg

console = Console()


def _status_line(job: TrainingJob, elapsed: int) -> Text:
    status_color = {
        "starting": "yellow",
        "training": "cyan",
        "succeeded": "green",
        "failed": "red",
        "canceled": "red",
    }.get(job.status, "white")
    mins, secs = divmod(elapsed, 60)
    return Text.assemble(
        "  Training: ",
        (job.status, f"bold {status_color}"),
        f"  [{mins:02d}:{secs:02d} elapsed]",
    )


def run_training(
    char: CharacterConfig,
    training_dir: Path,
    config: TrainingConfig,
    upload_to_runware: bool = True,
    verbose: bool = False,
    lora_version: int = 1,
) -> TrainingJob:
    """Submit training, poll to completion, download weights, optionally upload to Runware.

    Updates the character registry throughout.
    """
    client = make_training_client(config.provider)

    # --- Submit -----------------------------------------------------------
    console.print(f"\n[bold]Submitting training job[/bold] via [cyan]{config.provider}[/cyan]…")
    job = client.submit_training_job(training_dir, config, char.trigger_word, char.name)
    console.print(f"  Job ID: [dim]{job.job_id}[/dim]")

    reg.update(char.name, training_provider=config.provider, training_job_id=job.job_id, training_metadata=job.metadata)

    # --- Poll with live display ------------------------------------------
    start = time.time()
    poll_interval = 30

    with Live(console=console, refresh_per_second=1) as live:
        while job.status not in ("succeeded", "failed", "canceled"):
            elapsed = int(time.time() - start)
            live.update(_status_line(job, elapsed))
            time.sleep(poll_interval)
            job = client.poll_job(job)

    elapsed = int(time.time() - start)
    mins, secs = divmod(elapsed, 60)

    if job.status != "succeeded":
        console.print(f"\n[red]Training {job.status}.[/red] Error: {job.error or 'unknown'}")
        return job

    console.print(f"\n[green]Training succeeded[/green] in {mins}m {secs}s.")

    # --- Download weights -------------------------------------------------
    slug = char.name.lower().replace(" ", "_")
    weights_path = training_dir.parent / f"{slug}.safetensors"

    console.print(f"Downloading LoRA weights to [cyan]{weights_path}[/cyan]…")
    local_client = LocalStorageClient()
    local_client.download(job.lora_weights_url, weights_path)
    job = job.model_copy(update={"lora_local_path": str(weights_path)})

    reg.update(char.name, lora_local_path=str(weights_path), lora_weights_url=job.lora_weights_url)
    console.print("  Weights saved.")

    # --- Upload to Runware ------------------------------------------------
    if upload_to_runware:
        if not settings.RUNWARE_API_KEY:
            console.print("[yellow]RUNWARE_API_KEY not set — skipping Runware upload.[/yellow]")
        else:
            console.print("Uploading to Runware for inference…")
            try:
                runware_client = RunwareStorageClient(verbose=verbose)
                air = runware_client.upload(
                    weights_path,
                    char.name,
                    trigger_word=char.trigger_word,
                    download_url=job.lora_weights_url,
                    lora_version=lora_version,
                )
                reg.update(char.name, runware_model_air=air)
                console.print(f"  Runware AIR: [green]{air}[/green]")
            except Exception as e:
                console.print(f"[yellow]Runware upload failed (weights are still local):[/yellow] {e}")

    return job


def generate_test_scenes(
    char: CharacterConfig,
    test_dir: Path,
    num_scenes: int = 3,
    style_lora_id: Optional[str] = None,
) -> list[Path]:
    """Generate test inference scenes stacking character + optional style LoRA."""
    from ..clients.image_gen import RunwareClient

    client = RunwareClient()
    test_dir.mkdir(parents=True, exist_ok=True)

    entry = reg.get_character(char.name)
    if not entry or not entry.runware_model_air:
        console.print(
            "[yellow]Character LoRA not yet uploaded to Runware. "
            "Test scenes will be generated without character LoRA.[/yellow]"
        )
        char_air = None
    else:
        char_air = entry.runware_model_air

    # Build LoRA stack
    lora_stack = []
    if char_air:
        lora_stack.append({"model": char_air, "weight": settings.CHARACTER_LORA_WEIGHT})
    effective_style = style_lora_id or char.style_lora_id
    if effective_style:
        lora_stack.append({"model": effective_style, "weight": settings.STYLE_LORA_WEIGHT})

    test_prompts = [
        f"{char.trigger_word}, {char.age} {char.gender}, sitting at a table reading a book, warm cozy room, children's illustration",
        f"{char.trigger_word}, {char.age} {char.gender}, running through a magical forest, sunlight filtering through trees, children's illustration",
        f"{char.trigger_word}, {char.age} {char.gender}, looking up at a night sky full of stars, wondering expression, children's illustration",
        f"{char.trigger_word}, {char.age} {char.gender}, laughing with friends at a picnic, colorful scene, children's illustration",
        f"{char.trigger_word}, {char.age} {char.gender}, exploring a mysterious cave with a lantern, adventurous, children's illustration",
    ]

    saved: list[Path] = []
    for i, prompt in enumerate(test_prompts[:num_scenes], 1):
        console.print(f"  Generating test scene {i}/{num_scenes}…")
        try:
            images = client.generate(
                prompt,
                width=1024,
                height=1024,
                lora=lora_stack if lora_stack else None,
            )
            slug = char.name.lower().replace(" ", "_")
            path = test_dir / f"{slug}-scene-{i:02d}.png"
            RunwareClient.save_image(images[0], path)
            saved.append(path)
        except Exception as e:
            console.print(f"  [yellow]Test scene {i} failed: {e}[/yellow]")

    return saved
