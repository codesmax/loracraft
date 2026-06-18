"""Character LoRA pipeline CLI.

Commands:
  create-character   Full pipeline with review gates
  generate-reference Step 1 only: generate reference image
  train              Steps 3-5: curate → train → register
  list-characters    Show all trained characters
  test-character     Generate test scenes with a trained LoRA
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Optional

import click
import yaml
from rich.console import Console
from rich.table import Table
from rich import box

from .config import settings
from .models import CharacterConfig, TrainingConfig, TrainingJob
from . import registry as reg

console = Console()


# ---------------------------------------------------------------------------
# Character config helpers
# ---------------------------------------------------------------------------

def _load_char_config(config_path: Optional[str]) -> CharacterConfig:
    """Load from YAML/JSON file, or run interactive prompts."""
    if config_path:
        path = Path(config_path)
        text = path.read_text()
        if path.suffix in (".yaml", ".yml"):
            data = yaml.safe_load(text)
        else:
            import json
            data = json.loads(text)
        return CharacterConfig.model_validate(data)
    return _interactive_char_config()


def _interactive_char_config() -> CharacterConfig:
    console.print("\n[bold]Character Setup[/bold] — enter character details\n")

    def ask(prompt: str, required: bool = True) -> Optional[str]:
        while True:
            val = input(f"  {prompt}: ").strip()
            if val:
                return val
            if not required:
                return None
            console.print("  [yellow]This field is required.[/yellow]")

    name          = ask("Character name (e.g. Luna)")
    trigger_word  = ask("Trigger word — short unique token (e.g. ZNKL, BLFT)")
    gender        = ask("Gender (e.g. girl, boy, person)")
    age_raw       = ask("Age string for prompts (e.g. '9 years old' or '3-year-old toddler')")
    ethnicity     = ask("Ethnicity (e.g. East Asian, Black, South Asian, White, Latino)")
    hair          = ask("Hair (e.g. long red braids tied with yellow ribbons)")
    face          = ask("Face (e.g. round face, freckles, bright green eyes)")
    outfit        = ask("Outfit including footwear — keep consistent (e.g. blue denim overalls, red sneakers)")
    distinguishing = ask("Distinguishing features — optional (e.g. always carries a brown satchel) [Enter to skip]", required=False)
    style_lora_id  = ask("Style LoRA Runware AIR for test inference — optional [Enter to skip]", required=False)

    return CharacterConfig(
        name=name,
        trigger_word=trigger_word,
        gender=gender,
        age=age_raw,
        ethnicity=ethnicity,
        hair=hair,
        face=face,
        outfit=outfit,
        distinguishing_features=distinguishing or None,
        style_lora_id=style_lora_id or None,
    )


def _char_yaml_path(char_dir: Path, name: str) -> Path:
    return char_dir / f"{name.lower().replace(' ', '_')}.yaml"


def _parse_air_version(air: Optional[str]) -> int:
    """Extract the @N version from an AIR string. Returns 1 if absent or unparseable."""
    if air and "@" in air:
        try:
            return int(air.rsplit("@", 1)[1])
        except (ValueError, IndexError):
            pass
    return 1


def _save_char_config(char: CharacterConfig, char_dir: Path) -> None:
    char_dir.mkdir(parents=True, exist_ok=True)
    path = _char_yaml_path(char_dir, char.name)
    path.write_text(yaml.dump(char.model_dump(), allow_unicode=True, sort_keys=False))


# ---------------------------------------------------------------------------
# CLI group
# ---------------------------------------------------------------------------

@click.group()
def cli():
    """Character LoRA pipeline for kids' storybook illustrations."""


# ---------------------------------------------------------------------------
# create-character
# ---------------------------------------------------------------------------

@cli.command("create-character")
@click.option("--config", "-c", "config_path", default=None, type=click.Path(exists=True),
              help="Path to a YAML/JSON character config file. Runs interactive prompts if omitted.")
@click.option("--provider", "-p", "provider",
              type=click.Choice(["replicate", "fal", "runpod"]), default=None,
              help="Training provider. Overrides TRAINING_PROVIDER env var.")
@click.option("--steps", default=1000, show_default=True, help="Training steps.")
@click.option("--rank", default=16, show_default=True, help="LoRA rank (Replicate only).")
@click.option("--test-scenes", "num_test_scenes", default=3, show_default=True,
              help="Number of test scenes to generate after training.")
@click.option("--no-runware-upload", "skip_upload", is_flag=True, default=False,
              help="Skip uploading weights to Runware after training.")
@click.option("--verbose", "-v", is_flag=True, default=False,
              help="Print full Runware request/response payloads for debugging.")
def create_character(config_path, provider, steps, rank, num_test_scenes, skip_upload, verbose):
    """Run the full pipeline: design → approve → train → validate → register."""
    from .pipeline.generate import generate_reference_image, generate_training_images, _TRAINING_POSES
    from .pipeline.review import (
        review_gate, prompt_retry_adjustments, prompt_select_indices,
        wait_for_edit_confirmation, confirm_training_submission,
        review_test_scenes,
    )
    from .pipeline.train import run_training, generate_test_scenes
    from .clients.image_gen import RunwareClient
    from .models import RegistryEntry

    char = _load_char_config(config_path)
    effective_provider = provider or settings.TRAINING_PROVIDER
    char_dir = reg.character_dir(char.name)
    training_dir = char_dir / "training"
    test_dir = char_dir / "test"

    if config_path is None:
        _save_char_config(char, char_dir)

    # Pre-register so polling/update calls work
    entry = reg.get_character(char.name)
    if not entry:
        reg.register(RegistryEntry(
            name=char.name,
            trigger_word=char.trigger_word,
            character_dir=str(char_dir),
            style_lora_id=char.style_lora_id,
        ))

    image_client = RunwareClient(verbose=verbose)

    # -----------------------------------------------------------------------
    # Gate 1 — Reference image
    # -----------------------------------------------------------------------
    ref_image_path: Optional[Path] = None

    while True:
        console.print(f"\n[bold]Step 1[/bold] — Generating reference image for [cyan]{char.name}[/cyan]…")
        ref_image_path = generate_reference_image(char, char_dir, client=image_client)
        console.print(f"  Saved: [cyan]{ref_image_path}[/cyan]")

        choice = review_gate(
            title="Review Gate 1: Character Design",
            summary=(
                f"Review the reference image for [bold]{char.name}[/bold]. "
                "This image will anchor all training pose generation — check "
                "that features, outfit, and art style look right."
            ),
            paths=[ref_image_path],
            allow_edit=False,
        )

        if choice == "approve":
            break
        elif choice == "retry":
            adjustment = prompt_retry_adjustments(
                f"{char.age} {char.gender}, {char.hair}, {char.outfit}"
            )
            if adjustment:
                console.print(f"  [dim]Adjustment noted: {adjustment}[/dim]")
                console.print("  [dim](Apply edits to your character YAML or re-run with --config to use a modified description.)[/dim]")
        elif choice == "quit":
            console.print("Pipeline cancelled.")
            sys.exit(0)

    # -----------------------------------------------------------------------
    # Training image generation
    # -----------------------------------------------------------------------
    console.print(f"\n[bold]Step 2[/bold] — Generating training images for [cyan]{char.name}[/cyan]…")
    training_paths = generate_training_images(char, training_dir, client=image_client, verbose=verbose)

    # -----------------------------------------------------------------------
    # Gate 2 — Training set
    # -----------------------------------------------------------------------
    while True:
        choice = review_gate(
            title="Review Gate 2: Training Set",
            summary=(
                f"{len(training_paths)} images ready for training. "
                "Verify pose variety, consistent outfit, and good caption files."
            ),
            paths=training_paths,
            allow_edit=True,
            allow_select=True,
        )

        if choice == "approve":
            break
        elif choice == "select":
            indices = prompt_select_indices(len(_TRAINING_POSES))
            console.print(f"\n[bold]Regenerating {len(indices)} image(s)…[/bold]")
            generate_training_images(char, training_dir, indices=indices, client=image_client, verbose=verbose)
            training_paths = sorted(training_dir.glob("*.png"))
        elif choice == "edit":
            wait_for_edit_confirmation(training_dir)
            training_paths = sorted(training_dir.glob("*.png"))
            console.print(f"  Training set now has [green]{len(training_paths)}[/green] images.")
        elif choice == "retry":
            console.print(f"\n[bold]Regenerating training images[/bold]…")
            training_paths = generate_training_images(char, training_dir, client=image_client, verbose=verbose)
        elif choice == "quit":
            console.print("Pipeline cancelled.")
            sys.exit(0)

    # -----------------------------------------------------------------------
    # Training
    # -----------------------------------------------------------------------
    training_config = TrainingConfig(
        provider=effective_provider,
        steps=steps,
        rank=rank,
    )

    confirmed = confirm_training_submission(
        provider=effective_provider,
        steps=steps,
        num_images=len(training_paths),
    )
    if not confirmed:
        console.print("Training cancelled. Training images are saved — run [bold]loracraft train[/bold] later.")
        sys.exit(0)

    job = run_training(
        char,
        training_dir,
        training_config,
        upload_to_runware=not skip_upload,
        verbose=verbose,
    )

    if job.status != "succeeded":
        console.print("[red]Training did not succeed. Exiting.[/red]")
        sys.exit(1)

    # -----------------------------------------------------------------------
    # Gate 3 — Test scenes
    # -----------------------------------------------------------------------
    console.print(f"\n[bold]Step 3[/bold] — Generating [cyan]{num_test_scenes}[/cyan] test scenes…")
    test_paths = generate_test_scenes(char, test_dir, num_scenes=num_test_scenes)

    while True:
        choice = review_test_scenes(test_paths)

        if choice == "approve":
            console.print(f"\n[bold green]✓ {char.name} is ready![/bold green]")
            console.print(f"  Registry entry updated. Run [bold]loracraft list-characters[/bold] to verify.")
            break
        elif choice == "retry":
            console.print("Regenerating test scenes…")
            test_paths = generate_test_scenes(char, test_dir, num_scenes=num_test_scenes)
        elif choice == "quit":
            console.print("Pipeline complete (test scenes rejected — LoRA is still registered).")
            sys.exit(0)


# ---------------------------------------------------------------------------
# generate-reference
# ---------------------------------------------------------------------------

@cli.command("generate-reference")
@click.option("--config", "-c", "config_path", default=None, type=click.Path(exists=True))
def generate_reference(config_path):
    """Step 1 only: generate a front-view reference image."""
    from .pipeline.generate import generate_reference_image
    from .clients.image_gen import RunwareClient

    char = _load_char_config(config_path)
    char_dir = reg.character_dir(char.name)

    if config_path is None:
        _save_char_config(char, char_dir)

    console.print(f"\nGenerating reference image for [cyan]{char.name}[/cyan]…")
    ref_image_path = generate_reference_image(char, char_dir, client=RunwareClient())
    console.print(f"  Saved: [cyan]{ref_image_path}[/cyan]")


# ---------------------------------------------------------------------------
# train
# ---------------------------------------------------------------------------

@cli.command("train")
@click.argument("character_name")
@click.option("--images-dir", "images_dir", default=None, type=click.Path(exists=True),
              help="Path to curated training images directory. Defaults to characters/<name>/training/")
@click.option("--provider", "-p", "provider",
              type=click.Choice(["replicate", "fal", "runpod"]), default=None)
@click.option("--steps", default=1000, show_default=True)
@click.option("--rank", default=16, show_default=True, help="LoRA rank (Replicate only).")
@click.option("--no-runware-upload", "skip_upload", is_flag=True, default=False)
@click.option("--version", "lora_version", default=None, type=int,
              help="Runware AIR version slot (@N). Defaults to current version. "
              "Use a higher number to create a new parallel slot without overwriting the existing one.")
@click.option("--verbose", "-v", is_flag=True, default=False,
              help="Print full Runware request/response payloads for debugging.")
def train(character_name, images_dir, provider, steps, rank, skip_upload, lora_version, verbose):
    """Submit a training job for a character with pre-curated images."""
    from .pipeline.train import run_training
    from .pipeline.review import confirm_training_submission

    entry = reg.get_character(character_name)
    char_dir = reg.character_dir(character_name)

    if entry:
        char = CharacterConfig.model_validate(
            yaml.safe_load(_char_yaml_path(char_dir, character_name).read_text())
        )
    else:
        console.print(
            f"[yellow]'{character_name}' not found in registry. "
            "Run [bold]loracraft generate-reference[/bold] first, or provide a --config.[/yellow]"
        )
        sys.exit(1)

    training_dir = Path(images_dir) if images_dir else char_dir / "training"
    if not training_dir.exists():
        console.print(f"[red]Training directory not found: {training_dir}[/red]")
        sys.exit(1)

    num_images = len(list(training_dir.glob("*.png")))
    effective_provider = provider or settings.TRAINING_PROVIDER
    config = TrainingConfig(provider=effective_provider, steps=steps, rank=rank)

    resolved_version = lora_version if lora_version is not None else _parse_air_version(entry.runware_model_air if entry else None)
    if lora_version is not None:
        console.print(f"  [dim]AIR version: @{resolved_version}[/dim]")

    confirmed = confirm_training_submission(effective_provider, steps, num_images)
    if not confirmed:
        sys.exit(0)

    run_training(char, training_dir, config, upload_to_runware=not skip_upload, verbose=verbose, lora_version=resolved_version)


# ---------------------------------------------------------------------------
# training-status
# ---------------------------------------------------------------------------

@cli.command("training-status")
@click.argument("character_name")
@click.option("--watch", is_flag=True, default=False,
              help="Poll continuously until training completes.")
@click.option("--interval", default=30, show_default=True,
              help="Polling interval in seconds (--watch only).")
def training_status(character_name, watch, interval):
    """Check the training job status for a character."""
    import time
    from .clients.training import make_training_client

    entry = reg.get_character(character_name)
    if not entry:
        console.print(f"[red]Character '{character_name}' not found in registry.[/red]")
        sys.exit(1)
    if not entry.training_job_id:
        console.print(f"[yellow]No training job found for '{character_name}'.[/yellow]")
        sys.exit(1)

    client = make_training_client(entry.training_provider or settings.TRAINING_PROVIDER)
    job = TrainingJob(
        job_id=entry.training_job_id,
        provider=entry.training_provider or settings.TRAINING_PROVIDER,
        status="starting",
        metadata=entry.training_metadata,
    )

    status_color = {
        "starting": "yellow",
        "training": "cyan",
        "succeeded": "green",
        "failed": "red",
        "canceled": "red",
    }

    def print_status(j):
        color = status_color.get(j.status, "white")
        console.print(f"  [{color}]{j.status}[/{color}]", end="")
        if j.lora_weights_url:
            console.print(f"  →  {j.lora_weights_url}", end="")
        if j.error:
            console.print(f"  [red]{j.error}[/red]", end="")
        console.print()

    job = client.poll_job(job)
    console.print(f"\n[bold]{character_name}[/bold]  job [dim]{job.job_id}[/dim]")
    print_status(job)

    if watch and job.status not in ("succeeded", "failed", "canceled"):
        console.print(f"[dim]Watching — polling every {interval}s. Ctrl-C to stop.[/dim]")
        try:
            while job.status not in ("succeeded", "failed", "canceled"):
                time.sleep(interval)
                job = client.poll_job(job)
                print_status(job)
        except KeyboardInterrupt:
            console.print("\n[dim]Stopped.[/dim]")


# ---------------------------------------------------------------------------
# upload-lora
# ---------------------------------------------------------------------------

@cli.command("upload-lora")
@click.argument("character_name")
@click.option("--version", "lora_version", default=None, type=int,
              help="Runware AIR version slot (@N). Defaults to current version. "
              "Use a higher number to create a new parallel slot without overwriting the existing one.")
@click.option("--verbose", "-v", is_flag=True, default=False,
              help="Print each polling response while waiting for upload to complete.")
def upload_lora(character_name, lora_version, verbose):
    """Upload a trained character LoRA to Runware for inference."""
    from .clients.storage import RunwareStorageClient

    entry = reg.get_character(character_name)
    if not entry:
        console.print(f"[red]Character '{character_name}' not found in registry.[/red]")
        sys.exit(1)

    weights_path = Path(entry.lora_local_path) if entry.lora_local_path else None
    if not weights_path or not weights_path.exists():
        console.print(
            f"[red]No local LoRA weights found for '{character_name}'. "
            "Run [bold]loracraft train[/bold] first.[/red]"
        )
        sys.exit(1)

    char_dir = Path(entry.character_dir)
    char = CharacterConfig.model_validate(
        yaml.safe_load(_char_yaml_path(char_dir, character_name).read_text())
    )

    resolved_version = lora_version if lora_version is not None else _parse_air_version(entry.runware_model_air)

    console.print(f"\nUploading [cyan]{character_name}[/cyan] LoRA to Runware…")
    console.print(f"  Weights: [dim]{weights_path}[/dim]")
    if lora_version is not None:
        console.print(f"  [dim]AIR version: @{resolved_version}[/dim]")

    try:
        client = RunwareStorageClient(verbose=verbose)
        air = client.upload(
            weights_path,
            character_name,
            trigger_word=char.trigger_word,
            download_url=entry.lora_weights_url,
            lora_version=resolved_version,
        )
        reg.update(character_name, runware_model_air=air)
        console.print(f"  Runware AIR: [green]{air}[/green]")
    except Exception as e:
        console.print(f"[red]Upload failed:[/red] {e}")
        sys.exit(1)


# ---------------------------------------------------------------------------
# list-characters
# ---------------------------------------------------------------------------

@cli.command("list-characters")
def list_characters():
    """Show all characters in the registry."""
    characters = reg.all_characters()
    if not characters:
        console.print("[dim]No characters registered yet. Run [bold]loracraft create-character[/bold].[/dim]")
        return

    table = Table(title="Registered Characters", box=box.ROUNDED)
    table.add_column("Name", style="bold cyan")
    table.add_column("Trigger")
    table.add_column("Provider")
    table.add_column("LoRA (local)")
    table.add_column("Runware AIR")
    table.add_column("Created")

    for c in characters:
        local = "✓" if c.lora_local_path and Path(c.lora_local_path).exists() else "—"
        air = c.runware_model_air or "—"
        table.add_row(
            c.name,
            c.trigger_word,
            c.training_provider or "—",
            local,
            air,
            c.created_at[:10],
        )

    console.print(table)


# ---------------------------------------------------------------------------
# test-character
# ---------------------------------------------------------------------------

@cli.command("test-character")
@click.argument("character_name")
@click.option("--scenes", "num_scenes", default=3, show_default=True)
@click.option("--style-lora", "style_lora_id", default=None,
              help="Runware AIR of a style LoRA to stack (e.g. watercolor). "
              "Overrides character's default style LoRA.")
def test_character(character_name, num_scenes, style_lora_id):
    """Generate test scenes with a trained character LoRA."""
    from .pipeline.train import generate_test_scenes

    entry = reg.get_character(character_name)
    if not entry:
        console.print(f"[red]Character '{character_name}' not found in registry.[/red]")
        sys.exit(1)

    char_dir = Path(entry.character_dir)
    char = CharacterConfig.model_validate(
        yaml.safe_load(_char_yaml_path(char_dir, character_name).read_text())
    )
    test_dir = char_dir / "test"

    console.print(f"\nGenerating [cyan]{num_scenes}[/cyan] test scene(s) for [bold]{character_name}[/bold]…")
    paths = generate_test_scenes(char, test_dir, num_scenes=num_scenes, style_lora_id=style_lora_id)

    if paths:
        console.print(f"\n[green]{len(paths)} scene(s) saved to [cyan]{test_dir}[/cyan][/green]")
        for p in paths:
            console.print(f"  {p.name}")
    else:
        console.print("[red]No scenes were generated.[/red]")
