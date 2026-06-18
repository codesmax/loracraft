from __future__ import annotations

from datetime import datetime
from typing import Literal, Optional

from pydantic import BaseModel, Field


class CharacterConfig(BaseModel):
    """Describes a character's canonical appearance. This is the source of truth
    for prompt construction throughout the pipeline."""

    name: str = Field(description="Unique character name, used for directory and registry keys.")
    trigger_word: str = Field(
        description="Short unique token to embed in captions/prompts (e.g. 'ZNKL', 'TOK'). "
        "Should be a nonsense string not naturally present in FLUX's training data."
    )
    gender: str = Field(description="e.g. 'girl', 'boy', 'person'")
    age: str = Field(description="Age string used directly in prompts, e.g. '9 years old' or '3-year-old toddler'.")
    ethnicity: str = Field(description="e.g. 'East Asian', 'Black', 'South Asian', 'White'")
    hair: str = Field(description="e.g. 'long red braids tied with yellow ribbons'")
    face: str = Field(description="e.g. 'round face, freckles, bright green eyes'")
    outfit: str = Field(
        description="Canonical outfit including footwear — must be consistent across ALL training images. "
        "e.g. 'blue denim overalls over a white striped shirt, red sneakers'"
    )
    distinguishing_features: Optional[str] = Field(
        default=None,
        description="Any additional distinctive traits (e.g. 'always carries a small brown satchel')"
    )
    style_lora_id: Optional[str] = Field(
        default=None,
        description="Runware model ID for a style LoRA to apply at low weight during test inference only. "
        "Style LoRA should be at ZERO weight for training image generation."
    )



class TrainingConfig(BaseModel):
    """Hyperparameters for the LoRA training job."""

    provider: Literal["replicate", "fal", "runpod"] = "replicate"
    steps: int = Field(default=1000, ge=100, le=10000)
    rank: int = Field(
        default=16,
        ge=4,
        le=64,
        description="LoRA rank. 16–32 is the sweet spot for character identity. "
        "Replicate only — Fal fast-training uses a fixed internal rank."
    )
    trigger_word: Optional[str] = Field(
        default=None,
        description="Overrides CharacterConfig.trigger_word if set."
    )
    autocaption: bool = Field(
        default=False,
        description="If True, let the provider auto-generate captions. "
        "False = use the .txt files in the training directory (recommended)."
    )


class TrainingJob(BaseModel):
    job_id: str
    provider: Literal["replicate", "fal", "runpod"]
    status: Literal["starting", "training", "succeeded", "failed", "canceled"]
    lora_weights_url: Optional[str] = None
    lora_local_path: Optional[str] = None
    error: Optional[str] = None
    metadata: Optional[dict] = None


class RegistryEntry(BaseModel):
    """One character's record in the registry."""

    name: str
    trigger_word: str
    character_dir: str
    created_at: str = Field(default_factory=lambda: datetime.utcnow().isoformat())
    training_provider: Optional[str] = None
    training_job_id: Optional[str] = None
    lora_local_path: Optional[str] = None
    lora_weights_url: Optional[str] = None
    runware_model_air: Optional[str] = Field(
        default=None,
        description="Runware AIR (model ID) after uploading LoRA weights for inference."
    )
    style_lora_id: Optional[str] = None
    training_metadata: Optional[dict] = None


class Registry(BaseModel):
    characters: list[RegistryEntry] = Field(default_factory=list)
