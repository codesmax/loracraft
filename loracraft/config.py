from __future__ import annotations

import os
from pathlib import Path
from typing import Literal

from dotenv import load_dotenv

load_dotenv()


class Settings:
    # --- Runware (image generation / inference / model upload) ---
    RUNWARE_API_KEY: str = os.environ.get("RUNWARE_API_KEY", "")
    # Verify the correct AIR for FLUX.1-dev at https://runware.ai/models
    RUNWARE_FLUX_MODEL_ID: str = os.environ.get("RUNWARE_FLUX_MODEL_ID", "runware:101@1")
    # AIR source identifier — create yours at app.runware.ai → Models → Sources
    # Used to build uploaded model AIRs: <source>:<id>@<version>
    RUNWARE_MODEL_SOURCE: str = os.environ.get("RUNWARE_MODEL_SOURCE", "")

    # --- Replicate (training) ---
    REPLICATE_API_KEY: str = os.environ.get("REPLICATE_API_KEY", "")
    # Using latest version of ostris/flux-dev-lora-trainer at runtime
    REPLICATE_TRAINER_MODEL: str = "ostris/flux-dev-lora-trainer"
    # Your Replicate username — trained models are saved as <owner>/<trigger_word>
    REPLICATE_MODEL_OWNER: str = os.environ.get("REPLICATE_MODEL_OWNER", "")

    # --- S3-compatible object storage (for LoRA weight hosting pre-Runware upload) ---
    # Recommended: Cloudflare R2 — no egress fees, generous free tier.
    # Endpoint format for R2: https://<account_id>.r2.cloudflarestorage.com
    S3_ENDPOINT_URL: str = os.environ.get("S3_ENDPOINT_URL", "")
    S3_ACCESS_KEY_ID: str = os.environ.get("S3_ACCESS_KEY_ID", "")
    S3_SECRET_ACCESS_KEY: str = os.environ.get("S3_SECRET_ACCESS_KEY", "")
    S3_BUCKET_NAME: str = os.environ.get("S3_BUCKET_NAME", "")
    S3_REGION: str = os.environ.get("S3_REGION", "auto")
    # Presigned URL expiry in seconds — long enough for Runware to fetch the file.
    S3_PRESIGN_EXPIRY: int = int(os.environ.get("S3_PRESIGN_EXPIRY", "86400"))

    # --- Fal.ai (training, alternative) ---
    FAL_API_KEY: str = os.environ.get("FAL_API_KEY", "")
    FAL_TRAINER_ENDPOINT: str = "fal-ai/flux-lora-fast-training"

    # --- Defaults ---
    TRAINING_PROVIDER: Literal["replicate", "fal"] = os.environ.get(  # type: ignore[assignment]
        "TRAINING_PROVIDER", "replicate"
    )
    CHARACTERS_DIR: Path = Path("characters")
    REGISTRY_FILE: Path = CHARACTERS_DIR / "registry.json"

    # Inference stacking weights
    CHARACTER_LORA_WEIGHT: float = float(os.environ.get("CHARACTER_LORA_WEIGHT", "0.70"))
    STYLE_LORA_WEIGHT: float = float(os.environ.get("STYLE_LORA_WEIGHT", "0.85"))

    # Flux.1 Kontext [dev] — reference-anchored pose generation for training images
    RUNWARE_KONTEXT_MODEL_ID: str = os.environ.get("RUNWARE_KONTEXT_MODEL_ID", "runware:106@1")

    # Reference image (Gate 1) — portrait, used as Kontext identity anchor
    REFERENCE_WIDTH: int = 1024
    REFERENCE_HEIGHT: int = 1536

    # Training images (Kontext output) — 1024×1024 matches Flux.1-dev's native
    # training resolution and is the most reliable bucket for LoRA training
    TRAINING_WIDTH: int = 1024
    TRAINING_HEIGHT: int = 1024

settings = Settings()
