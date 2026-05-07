"""Image generation for the character pipeline.

Two phases:
  1. Reference image  — single front-view portrait for the design
                        review gate. Generated with the base Flux.1 model.
  2. Training images  — one image per pose, generated with
                        Flux.1 Kontext [dev]. The approved reference image is
                        the identity anchor; random seeds per call give stylistic
                        variety. No ControlNet, no img2img, no negative prompts.

Caption (.txt) files are written alongside each training image for Fal training.
"""

from __future__ import annotations

import base64
from pathlib import Path
from typing import Optional

from rich.console import Console

from ..clients.image_gen import RunwareClient
from ..config import settings
from ..models import CharacterConfig

console = Console()

NEGATIVE_PROMPT_REFERENCE = (
    "multiple people, extra limbs, distorted face, blurry, low quality, "
    "text, watermark, signature, frame, border"
)

# Playground default; controls how far into the diffusion process Kontext
# guidance is applied. 75 is the Runware default — omit by setting to None.
_KONTEXT_GUIDANCE_END = 75

_TRAINING_POSES = [
    # Standing — varied expressions
    "standing, facing forward, arms at sides, cheerful smile",
    "standing, side profile, arms relaxed, calm expression",
    "standing, three-quarter view, gentle smile, relaxed",
    "standing, one arm raised, curious expression, looking up",
    "standing, both arms raised wide, excited expression",
    "standing, one arm raised high waving, happy expression",
    "standing, arms crossed, confident expression",
    "standing, hand on hip, determined expression",
    # Movement & interaction
    "walking, three-quarter view, natural stride, happy expression",
    "standing, arm extended forward pointing, curious expression",
    # Action
    "jumping, one arm raised, mid-air, excited expression",
    "crouching, low position, curious expression",
    "standing, both arms raised in celebration, joyful expression",
    "jumping, knees bent, mid-air, laughing expression",
    "dancing, energetic, arms wide, knees bent, joyful expression",
    # Seated
    "seated, front view, upright, thoughtful expression",
    "sitting cross-legged on floor, front view, smiling",
    "seated, three-quarter view, pensive expression, looking to the side",
    # Facial closeups — strengthen face identity in training
    "close-up portrait, face fill, cheerful smile, looking at viewer",
    "close-up portrait, face fill, laughing expression, head slightly tilted",
]


def _build_character_description(char: CharacterConfig) -> str:
    parts = [
        char.age,
        char.gender,
        char.ethnicity,
        char.face,
        char.hair,
        char.outfit,
    ]
    if char.distinguishing_features:
        parts.append(char.distinguishing_features)
    return ", ".join(parts)


def _encode_image_uri(path: Path) -> str:
    """Return image as a data URI (required by Runware's referenceImages field)."""
    b64 = base64.b64encode(path.read_bytes()).decode()
    return f"data:image/png;base64,{b64}"


def build_reference_image_prompt(char: CharacterConfig) -> str:
    """Prompt for the front-view reference image (Gate 1, design review)."""
    desc = _build_character_description(char)
    return (
        f"{char.trigger_word}, {desc}, "
        "front view, full body, isolated figure, "
        "high resolution, clear details, safe, fully clothed, "
        "children's storybook character illustration"
    )


def build_kontext_pose_prompt(pose_desc: str) -> str:
    """Minimal Kontext prompt — identity comes from the reference image, not the prompt."""
    framing = "isolated figure" if pose_desc.startswith("close-up portrait") else "full body, isolated figure"
    return f"{pose_desc}, {framing}"


def generate_reference_image(
    char: CharacterConfig,
    reference_dir: Path,
    client: Optional[RunwareClient] = None,
) -> Path:
    """Generate a single front-view reference portrait. Returns the saved path."""
    client = client or RunwareClient()
    reference_dir.mkdir(parents=True, exist_ok=True)

    prompt = build_reference_image_prompt(char)
    console.print(f"[dim]Reference image prompt:[/dim] {prompt[:120]}…")

    images = client.generate(
        prompt,
        negative_prompt=NEGATIVE_PROMPT_REFERENCE,
        width=settings.REFERENCE_WIDTH,
        height=settings.REFERENCE_HEIGHT,
        num_images=1,
    )
    dest = reference_dir / "reference.png"
    RunwareClient.save_image(images[0], dest)
    return dest


def generate_training_images(
    char: CharacterConfig,
    training_dir: Path,
    client: Optional[RunwareClient] = None,
    verbose: bool = False,
    indices: Optional[list[int]] = None,
) -> list[Path]:
    """Generate training images using Flux.1 Kontext [dev].

    The approved reference image is the identity anchor for every call.
    Each call uses a random seed for stylistic variety across the training set.
    Output is 1024×1024 to match Flux.1-dev's native training resolution.

    Args:
        indices: 1-based slot numbers to (re)generate. Regenerates all when omitted.
    """
    client = client or RunwareClient(verbose=verbose)
    training_dir.mkdir(parents=True, exist_ok=True)

    reference_image = settings.CHARACTERS_DIR / char.name.lower().replace(" ", "_") / "reference.png"
    if not reference_image.exists():
        raise FileNotFoundError(
            f"Reference image not found: {reference_image}\n"
            "Run 'generate-reference' and approve Gate 1 before generating training images."
        )

    ref_uri = _encode_image_uri(reference_image)
    desc = _build_character_description(char)

    # Build (1-based slot, pose_desc) pairs for the images to generate.
    if indices is not None:
        slots = [
            (i, _TRAINING_POSES[i - 1])
            for i in sorted(set(indices))
            if 1 <= i <= len(_TRAINING_POSES)
        ]
    else:
        slots = list(enumerate(_TRAINING_POSES, start=1))

    console.print(f"  [dim]Generating {len(slots)} training image(s) via Kontext…[/dim]")

    all_requests = [
        {
            "prompt": build_kontext_pose_prompt(pose_desc),
            "model": settings.RUNWARE_KONTEXT_MODEL_ID,
            "reference_images": [ref_uri],
            "kontext_guidance_end": _KONTEXT_GUIDANCE_END,
            "cfg_scale": 2.5,
            "width": settings.TRAINING_WIDTH,
            "height": settings.TRAINING_HEIGHT,
        }
        for _, pose_desc in slots
    ]

    all_images = client.generate_batch(all_requests)

    saved: list[Path] = []
    for (slot, pose_desc), images in zip(slots, all_images):
        if not images:
            console.print(f"  [yellow]Skipped pose {slot} — inference returned no result[/yellow]")
            continue
        slug = char.name.lower().replace(" ", "_")
        dest = training_dir / f"{slug}-{slot:02d}.png"
        RunwareClient.save_image(images[0], dest)
        dest.with_suffix(".txt").write_text(f"{char.trigger_word}, {desc}, {pose_desc}")
        saved.append(dest)

    console.print(f"  [green]{len(saved)}[/green] training image(s) saved.")
    return saved
