"""LoRA training client abstraction.

Supports Replicate (ostris/flux-dev-lora-trainer), Fal.ai
(fal-ai/flux-lora-fast-training), and RunPod (AI Toolkit pod, Flux.2 Klein 4B).
Selected by TrainingConfig.provider.
"""

from __future__ import annotations

import base64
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
# RunPod implementation
# ---------------------------------------------------------------------------

class RunpodTrainingClient(LoRATrainingClient):
    """Trains LoRA on Flux.2 Klein 4B via an ostris/aitoolkit:latest RunPod pod.

    Flow:
    1. Zip training images → upload to R2 (pod fetches via presigned GET URL).
    2. Generate a presigned PUT URL so the pod can upload its output without
       needing S3 credentials inside the container.
    3. Create a RunPod pod with the startup script and config injected as env vars.
    4. poll_job() checks R2 for the output .safetensors; on detection it terminates
       the pod and returns a presigned GET URL as lora_weights_url.
    """

    def __init__(self, api_key: Optional[str] = None):
        import runpod as _runpod
        self._rp = _runpod
        key = api_key or settings.RUNPOD_API_KEY
        if not key:
            raise ValueError("RUNPOD_API_KEY is not set. Add it to your .env file.")
        self._rp.api_key = key

        if not all([settings.S3_ENDPOINT_URL, settings.S3_ACCESS_KEY_ID,
                    settings.S3_SECRET_ACCESS_KEY, settings.S3_BUCKET_NAME]):
            raise ValueError(
                "S3 storage must be configured for RunPod training "
                "(dataset staging + output retrieval). Set S3_ENDPOINT_URL, "
                "S3_ACCESS_KEY_ID, S3_SECRET_ACCESS_KEY, and S3_BUCKET_NAME."
            )
        import boto3
        self._s3 = boto3.client(
            "s3",
            endpoint_url=settings.S3_ENDPOINT_URL,
            aws_access_key_id=settings.S3_ACCESS_KEY_ID,
            aws_secret_access_key=settings.S3_SECRET_ACCESS_KEY,
            region_name=settings.S3_REGION,
        )

    # --- S3 helpers ----------------------------------------------------------

    def _upload_dataset(self, images_dir: Path, character_name: str) -> str:
        """Zip training images, upload to R2, return presigned GET URL."""
        zip_bytes = _zip_training_dir(images_dir)
        key = f"runpod-training/{character_name.lower()}/dataset.zip"
        self._s3.put_object(
            Bucket=settings.S3_BUCKET_NAME,
            Key=key,
            Body=zip_bytes,
            ContentType="application/zip",
        )
        return self._s3.generate_presigned_url(
            "get_object",
            Params={"Bucket": settings.S3_BUCKET_NAME, "Key": key},
            ExpiresIn=settings.S3_PRESIGN_EXPIRY,
        )

    def _upload_config(self, yaml_str: str, character_name: str) -> str:
        """Upload AI Toolkit YAML config to R2, return presigned GET URL."""
        key = f"runpod-training/{character_name.lower()}/config.yaml"
        self._s3.put_object(
            Bucket=settings.S3_BUCKET_NAME,
            Key=key,
            Body=yaml_str.encode(),
            ContentType="text/yaml",
        )
        return self._s3.generate_presigned_url(
            "get_object",
            Params={"Bucket": settings.S3_BUCKET_NAME, "Key": key},
            ExpiresIn=settings.S3_PRESIGN_EXPIRY,
        )

    def _output_key(self, character_name: str) -> str:
        return f"runpod-training/{character_name.lower()}/lora.safetensors"

    def _presigned_put(self, key: str) -> str:
        return self._s3.generate_presigned_url(
            "put_object",
            Params={"Bucket": settings.S3_BUCKET_NAME, "Key": key},
            ExpiresIn=settings.S3_PRESIGN_EXPIRY,
        )

    def _presigned_get(self, key: str) -> str:
        return self._s3.generate_presigned_url(
            "get_object",
            Params={"Bucket": settings.S3_BUCKET_NAME, "Key": key},
            ExpiresIn=settings.S3_PRESIGN_EXPIRY,
        )

    def _output_exists(self, key: str) -> bool:
        try:
            self._s3.head_object(Bucket=settings.S3_BUCKET_NAME, Key=key)
            return True
        except Exception:
            return False

    # --- Config / script generation ------------------------------------------

    def _ai_toolkit_config(self, trigger_word: str, steps: int, rank: int) -> str:
        """AI Toolkit YAML for Flux.2 Klein 4B LoRA training."""
        import yaml as _yaml
        cfg = {
            "job": "extension",
            "config": {
                "name": "lora",
                "process": [{
                    "type": "diffusion_trainer",
                    "training_folder": "/workspace/output",
                    "device": "cuda:0",
                    "trigger_word": trigger_word,
                    "performance_log_every": 10,
                    "network": {
                        "type": "lora",
                        "linear": rank,
                        "linear_alpha": rank,
                    },
                    "save": {
                        "dtype": "bf16",
                        "save_every": steps,
                        "max_step_saves_to_keep": 1,
                    },
                    "datasets": [{
                        "folder_path": "/workspace/train_data",
                        "caption_ext": "txt",
                        "caption_dropout_rate": 0.05,
                        "cache_latents_to_disk": True,
                        "resolution": [512, 768, 1024],
                    }],
                    "train": {
                        "batch_size": 1,
                        "steps": steps,
                        "gradient_accumulation": 1,
                        "train_unet": True,
                        "train_text_encoder": False,
                        "gradient_checkpointing": True,
                        "noise_scheduler": "flowmatch",
                        "optimizer": "adamw8bit",
                        "optimizer_params": {"weight_decay": 0.0001},
                        "timestep_type": "weighted",
                        "lr": 1e-4,
                        "ema_config": {"use_ema": False},
                        "dtype": "bf16",
                        "unload_text_encoder": True,
                        "bypass_guidance_embedding": False,
                        "do_differential_guidance": True,
                        "differential_guidance_scale": 3,
                        "disable_sampling": True,
                    },
                    "model": {
                        "arch": "flux2_klein_4b",
                        "name_or_path": settings.RUNPOD_BASE_MODEL,
                        "quantize": True,
                        "qtype": "qfloat8",
                        "quantize_te": True,
                        "qtype_te": "qfloat8",
                        "low_vram": True,
                    },
                    "sample": {
                        "sampler": "flowmatch",
                        "sample_every": steps,
                        "width": 512,
                        "height": 512,
                        "samples": [],
                        "seed": 42,
                        "guidance_scale": 1,
                        "sample_steps": 4,
                    },
                }],
            },
            "meta": {"name": "Flux.2 Klein 4B LoRA — loracraft", "version": "1.0"},
        }
        return _yaml.dump(cfg, allow_unicode=True, sort_keys=False)

    @staticmethod
    def _startup_script() -> str:
        return r"""#!/bin/bash
set -euo pipefail
exec 2>&1
echo "=== loracraft RunPod training ==="

rm -rf /workspace/train_data && mkdir -p /workspace/train_data
echo "Downloading dataset..."
wget -q -O /tmp/dataset.zip "$DATASET_URL" || curl -sL -o /tmp/dataset.zip "$DATASET_URL"
cd /workspace/train_data && unzip -qo /tmp/dataset.zip
echo "Dataset ready: $(ls /workspace/train_data | wc -l) files"

echo "Downloading config..."
curl -sLf "$CONFIG_URL" > /workspace/train_config.yaml
echo "Config ready."

cd /app/ai-toolkit
echo "Using ai-toolkit: $(pwd)"
python run.py /workspace/train_config.yaml
echo "Training complete."

OUTPUT=$(find /workspace/output -name "*.safetensors" 2>/dev/null | sort | tail -1)
if [ -z "$OUTPUT" ]; then
    echo "ERROR: No .safetensors found in /workspace/output"; exit 1
fi
echo "Uploading output: $OUTPUT ($(du -h "$OUTPUT" | cut -f1))"
curl -s -X PUT "$OUTPUT_PUT_URL" \
    -H "Content-Type: application/octet-stream" \
    --data-binary @"$OUTPUT"
echo "Done."
"""

    # --- LoRATrainingClient interface ----------------------------------------

    def submit_training_job(
        self,
        images_dir: Path,
        config: TrainingConfig,
        trigger_word: str,
        character_name: str,
    ) -> TrainingJob:
        trigger = config.trigger_word or trigger_word
        output_key = self._output_key(character_name)

        dataset_url = self._upload_dataset(images_dir, character_name)
        output_put_url = self._presigned_put(output_key)

        yaml_str = self._ai_toolkit_config(trigger, config.steps, config.rank)
        config_url = self._upload_config(yaml_str, character_name)
        script_b64 = base64.b64encode(self._startup_script().encode()).decode()

        env = {
            "DATASET_URL": dataset_url,
            "OUTPUT_PUT_URL": output_put_url,
            "CONFIG_URL": config_url,
        }
        if settings.RUNPOD_HF_TOKEN:
            env["HF_TOKEN"] = settings.RUNPOD_HF_TOKEN

        pod = self._rp.create_pod(
            name=f"loracraft-{character_name.lower()[:20]}",
            image_name="ostris/aitoolkit:latest",
            gpu_type_id=settings.RUNPOD_GPU_TYPE_ID,
            cloud_type=settings.RUNPOD_CLOUD_TYPE,
            gpu_count=1,
            volume_in_gb=0,
            container_disk_in_gb=settings.RUNPOD_CONTAINER_DISK_GB,
            env=env,
            docker_args=f"bash -c 'echo {script_b64} | base64 -d | bash'",
        )

        pod_id = pod.get("id") or pod.get("podId") or str(pod)
        return TrainingJob(
            job_id=pod_id,
            provider="runpod",
            status="starting",
            metadata={"r2_output_key": output_key},
        )

    def poll_job(self, job: TrainingJob) -> TrainingJob:
        output_key = (job.metadata or {}).get("r2_output_key")

        if output_key and self._output_exists(output_key):
            try:
                self._rp.terminate_pod(job.job_id)
            except Exception:
                pass
            return job.model_copy(update={
                "status": "succeeded",
                "lora_weights_url": self._presigned_get(output_key),
            })

        try:
            pod = self._rp.get_pod(job.job_id)
            pod_status = (pod.get("desiredStatus") or pod.get("status") or "").upper()
            if pod_status in ("EXITED", "DEAD", "FAILED"):
                return job.model_copy(update={
                    "status": "failed",
                    "error": f"Pod terminated without producing output (status: {pod_status})",
                })
        except Exception:
            pass

        current = "starting" if job.status == "starting" else "training"
        return job.model_copy(update={"status": current})


# ---------------------------------------------------------------------------
# Factory
# ---------------------------------------------------------------------------

def make_training_client(
    provider: Literal["replicate", "fal", "runpod"] = "replicate",
) -> LoRATrainingClient:
    if provider == "replicate":
        return ReplicateTrainingClient()
    elif provider == "fal":
        return FalTrainingClient()
    elif provider == "runpod":
        return RunpodTrainingClient()
    else:
        raise ValueError(f"Unknown training provider: {provider!r}. Choose 'replicate', 'fal', or 'runpod'.")
