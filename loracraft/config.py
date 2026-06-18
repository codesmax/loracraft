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

    # --- RunPod (training, Flux.2 Klein 4B via AI Toolkit pod) ---
    RUNPOD_API_KEY: str = os.environ.get("RUNPOD_API_KEY", "")
    # GPU type ID as shown in RunPod's GPU catalog
    RUNPOD_GPU_TYPE_ID: str = os.environ.get("RUNPOD_GPU_TYPE_ID", "NVIDIA RTX PRO 4500 Blackwell")
    # "SECURE" or "COMMUNITY" (community is cheaper but may have availability gaps)
    RUNPOD_CLOUD_TYPE: str = os.environ.get("RUNPOD_CLOUD_TYPE", "SECURE")
    # HuggingFace token — required if the base model is gated (likely for Klein)
    RUNPOD_HF_TOKEN: str = os.environ.get("RUNPOD_HF_TOKEN", "")
    # HuggingFace repo for the base model to train on
    RUNPOD_BASE_MODEL: str = os.environ.get("RUNPOD_BASE_MODEL", "black-forest-labs/FLUX.2-klein-base-4B")
    # Container disk size in GB (must fit the base model download + training cache + output)
    RUNPOD_CONTAINER_DISK_GB: int = int(os.environ.get("RUNPOD_CONTAINER_DISK_GB", "50"))

    # --- Defaults ---
    TRAINING_PROVIDER: Literal["replicate", "fal", "runpod"] = os.environ.get(  # type: ignore[assignment]
        "TRAINING_PROVIDER", "replicate"
    )
    CHARACTERS_DIR: Path = Path("characters")
    REGISTRY_FILE: Path = CHARACTERS_DIR / "registry.json"

    # Inference stacking weights
    CHARACTER_LORA_WEIGHT: float = float(os.environ.get("CHARACTER_LORA_WEIGHT", "0.70"))
    STYLE_LORA_WEIGHT: float = float(os.environ.get("STYLE_LORA_WEIGHT", "0.85"))

    # Runware architecture string for LoRA upload — "flux1d" for Flux.1-dev,
    # update to the appropriate value for Flux.2 Klein (check Runware docs)
    RUNWARE_LORA_ARCHITECTURE: str = os.environ.get("RUNWARE_LORA_ARCHITECTURE", "flux1d")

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
