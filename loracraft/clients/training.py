"""LoRA training client abstraction.

Supports Replicate (ostris/flux-dev-lora-trainer) and Fal.ai
(fal-ai/flux-lora-fast-training). Selected by TrainingConfig.provider.
"""

from __future__ import annotations

import io
import time
import zipfile
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Literal, Optional

from ..config import settings
from ..models import TrainingConfig, TrainingJob


class LoRATrainingClient(ABC):
    @abstractmethod
    def submit_training_job(
        self,
        images_dir: Path,
        config: TrainingConfig,
        trigger_word: str,
        character_name: str,
    ) -> TrainingJob:
        """Zip the training directory and submit. Returns a job with status 'starting'."""

    @abstractmethod
    def poll_job(self, job: TrainingJob) -> TrainingJob:
        """Return an updated TrainingJob. Call until status is 'succeeded' or 'failed'."""

    def wait_for_completion(
        self,
        job: TrainingJob,
        poll_interval: int = 30,
        on_poll=None,
    ) -> TrainingJob:
        """Block until training finishes, polling every `poll_interval` seconds.

        `on_poll` is an optional callback(job) called after each poll — use it
        to update a progress display.
        """
        while job.status not in ("succeeded", "failed", "canceled"):
            time.sleep(poll_interval)
            job = self.poll_job(job)
            if on_poll:
                on_poll(job)
        return job


def _zip_training_dir(images_dir: Path) -> bytes:
    """Return an in-memory ZIP of all .png/.jpg/.jpeg/.txt files in images_dir."""
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as zf:
        for f in sorted(images_dir.iterdir()):
            if f.suffix.lower() in (".png", ".jpg", ".jpeg", ".txt"):
                zf.write(f, f.name)
    return buf.getvalue()


# ---------------------------------------------------------------------------
# Replicate implementation
# ---------------------------------------------------------------------------

class ReplicateTrainingClient(LoRATrainingClient):
    """Uses ostris/flux-dev-lora-trainer via the Replicate Trainings API.

    Rank is configurable (16–32 recommended for character LoRAs).
    The Replicate Python SDK handles zip file upload automatically when
    you pass a file-like object to input_images.
    """

    def __init__(self, api_key: Optional[str] = None):
        import replicate  # local import so the package is optional at install time
        self._replicate = replicate
        key = api_key or settings.REPLICATE_API_KEY
        if not key:
            raise ValueError("REPLICATE_API_KEY is not set. Add it to your .env file.")
        import os
        os.environ["REPLICATE_API_TOKEN"] = key

    def _latest_version(self) -> str:
        model = self._replicate.models.get(settings.REPLICATE_TRAINER_MODEL)
        return model.latest_version.id

    def _ensure_destination(self, owner: str, name: str) -> None:
        try:
            self._replicate.models.get(f"{owner}/{name}")
        except Exception:
            self._replicate.models.create(
                owner,
                name,
                visibility="private",
                hardware="cpu",
                description=f"LoRA weights for character '{name}'",
            )

    def submit_training_job(
        self,
        images_dir: Path,
        config: TrainingConfig,
        trigger_word: str,
        character_name: str,
    ) -> TrainingJob:
        if not settings.REPLICATE_MODEL_OWNER:
            raise ValueError(
                "REPLICATE_MODEL_OWNER is not set. "
                "Add it to your .env file (your Replicate username)."
            )
        zip_bytes = _zip_training_dir(images_dir)
        trigger = config.trigger_word or trigger_word
        model_name = f"lora-char-{character_name.lower().replace(' ', '-')}"
        destination = f"{settings.REPLICATE_MODEL_OWNER}/{model_name}"
        self._ensure_destination(settings.REPLICATE_MODEL_OWNER, model_name)

        training = self._replicate.trainings.create(
            version=f"{settings.REPLICATE_TRAINER_MODEL}:{self._latest_version()}",
            destination=destination,
            input={
                "input_images": io.BytesIO(zip_bytes),
                "trigger_word": trigger,
                "steps": config.steps,
                "lora_rank": config.rank,
                "autocaption": config.autocaption,
                # Disable autocaption — we supply our own .txt captions
                "autocaption_prefix": f"a photo of {trigger}, " if config.autocaption else "",
            },
        )
        return TrainingJob(
            job_id=training.id,
            provider="replicate",
            status="starting",
        )

    def poll_job(self, job: TrainingJob) -> TrainingJob:
        training = self._replicate.trainings.get(job.job_id)
        status_map = {
            "starting": "starting",
            "processing": "training",
            "succeeded": "succeeded",
            "failed": "failed",
            "canceled": "canceled",
        }
        status = status_map.get(training.status, "training")
        lora_url = None
        if status == "succeeded" and training.output:
            # Output is typically {"weights": "https://..."} or a direct URL string
            out = training.output
            lora_url = out.get("weights") if isinstance(out, dict) else str(out)

        return job.model_copy(update={
            "status": status,
            "lora_weights_url": lora_url,
            "error": training.error if status == "failed" else None,
        })


# ---------------------------------------------------------------------------
# Fal.ai implementation
# ---------------------------------------------------------------------------

class FalTrainingClient(LoRATrainingClient):
    """Uses fal-ai/flux-lora-fast-training.

    Note: Fal.ai does not expose LoRA rank — it's fixed internally. Learning
    rate is also fixed. The subject-masking feature (create_masks=True) is on
    by default and helps focus training loss on the character.
    """

    def __init__(self, api_key: Optional[str] = None):
        import fal_client  # local import
        self._fal = fal_client
        key = api_key or settings.FAL_API_KEY
        if not key:
            raise ValueError("FAL_API_KEY is not set. Add it to your .env file.")
        import os
        os.environ["FAL_KEY"] = key

    def submit_training_job(
        self,
        images_dir: Path,
        config: TrainingConfig,
        trigger_word: str,
        character_name: str,
    ) -> TrainingJob:
        zip_bytes = _zip_training_dir(images_dir)
        trigger = config.trigger_word or trigger_word

        # Upload the zip to Fal storage to get a URL
        zip_url = self._fal.upload(zip_bytes, "application/zip")

        handle = self._fal.submit(
            settings.FAL_TRAINER_ENDPOINT,
            arguments={
                "images_data_url": zip_url,
                "trigger_word": trigger,
                "steps": config.steps,
                "is_style": False,   # character LoRA, not style
                "create_masks": True,
            },
        )
        return TrainingJob(
            job_id=handle.request_id,
            provider="fal",
            status="starting",
        )

    def poll_job(self, job: TrainingJob) -> TrainingJob:
        from fal_client import Queued, InProgress, Completed

        status_resp = self._fal.status(settings.FAL_TRAINER_ENDPOINT, job.job_id, with_logs=False)

        if isinstance(status_resp, Completed):
            status = "succeeded"
        elif isinstance(status_resp, InProgress):
            status = "training"
        elif isinstance(status_resp, Queued):
            status = "starting"
        else:
            status = "training"

        lora_url = None
        if status == "succeeded":
            try:
                result = self._fal.result(settings.FAL_TRAINER_ENDPOINT, job.job_id)
                lora_url = result.get("diffusers_lora_file", {}).get("url")
            except Exception:
                pass

        return job.model_copy(update={
            "status": status,
            "lora_weights_url": lora_url,
        })


# ---------------------------------------------------------------------------
# Factory
# ---------------------------------------------------------------------------

def make_training_client(
    provider: Literal["replicate", "fal"] = "replicate",
) -> LoRATrainingClient:
    if provider == "replicate":
        return ReplicateTrainingClient()
    elif provider == "fal":
        return FalTrainingClient()
    else:
        raise ValueError(f"Unknown training provider: {provider!r}. Choose 'replicate' or 'fal'.")
