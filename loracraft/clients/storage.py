"""Weight storage abstraction.

After training:
  1. LocalStorageClient.download() — fetch weights from training provider URL to disk.
  2. RunwareStorageClient.upload() — register the model with Runware for inference.

Runware downloads the weights from a URL you provide via the SDK's modelUpload()
call (WebSocket, awaits the full pipeline until status=ready). The weights must be
publicly accessible. Replicate training outputs a .tar archive, so we extract the
.safetensors during download and stage it in S3-compatible storage (R2) to get a
clean public URL. Fal is kept as a secondary fallback when S3 is not configured.
"""

from __future__ import annotations

import asyncio
import hashlib
import io
import tarfile
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Optional

import httpx
from rich.console import Console

from ..config import settings

_console = Console()



class LoRAStorageClient(ABC):
    @abstractmethod
    def upload(
        self,
        weights_path: Path,
        character_name: str,
        *,
        trigger_word: Optional[str] = None,
        download_url: Optional[str] = None,
    ) -> str:
        """Upload/register weights and return an identifier (path or AIR)."""


class LocalStorageClient(LoRAStorageClient):
    """Downloads remote LoRA weights to a local path."""

    def download(self, url: str, dest: Path) -> Path:
        dest.parent.mkdir(parents=True, exist_ok=True)
        resp = httpx.get(url, timeout=120, follow_redirects=True)
        resp.raise_for_status()
        content = resp.content
        if tarfile.is_tarfile(io.BytesIO(content)):
            with tarfile.open(fileobj=io.BytesIO(content)) as tf:
                member = next(
                    (m for m in tf.getmembers() if m.name.endswith(".safetensors")),
                    None,
                )
                if member is None:
                    raise RuntimeError("Tar archive from training provider contains no .safetensors file.")
                content = tf.extractfile(member).read()
        dest.write_bytes(content)
        return dest

    def upload(
        self,
        weights_path: Path,
        character_name: str,
        *,
        trigger_word: Optional[str] = None,
        download_url: Optional[str] = None,
    ) -> str:
        return str(weights_path.resolve())


class S3StorageClient:
    """Uploads a file to any S3-compatible bucket and returns a presigned GET URL.

    Cloudflare R2 is recommended: no egress fees, 10GB free tier, S3-compatible.
    Endpoint URL format: https://<account_id>.r2.cloudflarestorage.com
    """

    def __init__(self):
        if not all([settings.S3_ENDPOINT_URL, settings.S3_ACCESS_KEY_ID,
                    settings.S3_SECRET_ACCESS_KEY, settings.S3_BUCKET_NAME]):
            raise ValueError(
                "S3 storage not configured. Set S3_ENDPOINT_URL, S3_ACCESS_KEY_ID, "
                "S3_SECRET_ACCESS_KEY, and S3_BUCKET_NAME in your .env file."
            )
        import boto3
        self._client = boto3.client(
            "s3",
            endpoint_url=settings.S3_ENDPOINT_URL,
            aws_access_key_id=settings.S3_ACCESS_KEY_ID,
            aws_secret_access_key=settings.S3_SECRET_ACCESS_KEY,
            region_name=settings.S3_REGION,
        )
        self._bucket = settings.S3_BUCKET_NAME

    def upload_and_presign(self, path: Path, key: str) -> str:
        """Upload a file and return a presigned URL valid for S3_PRESIGN_EXPIRY seconds."""
        with path.open("rb") as f:
            self._client.upload_fileobj(f, self._bucket, key)
        return self._client.generate_presigned_url(
            "get_object",
            Params={"Bucket": self._bucket, "Key": key},
            ExpiresIn=settings.S3_PRESIGN_EXPIRY,
        )


class RunwareStorageClient(LoRAStorageClient):
    """Registers a trained LoRA with Runware via the Model Upload API.

    Prerequisites:
      - RUNWARE_API_KEY set in .env
      - RUNWARE_MODEL_SOURCE set in .env — create a source identifier at
        app.runware.ai → Models → Sources before first use.

    Upload flow:
      1. Obtain a public downloadURL (S3/R2 staging or Fal fallback).
      2. Submit modelUpload via the Runware SDK (WebSocket), which awaits
         the full pipeline (validated → downloaded → optimized → stored → ready).
      3. Return the AIR for use in imageInference lora arrays.

    The AIR is deterministically derived from the character name so re-running
    a training job updates the same model entry (same id, incremented version).
    """

    def __init__(self, api_key: Optional[str] = None, source: Optional[str] = None, verbose: bool = False):
        self._api_key = api_key or settings.RUNWARE_API_KEY
        self._source = source or settings.RUNWARE_MODEL_SOURCE
        self._verbose = verbose
        if not self._api_key:
            raise ValueError("RUNWARE_API_KEY is not set. Add it to your .env file.")
        if not self._source:
            raise ValueError(
                "RUNWARE_MODEL_SOURCE is not set. Create a source identifier at "
                "app.runware.ai → Models → Sources, then add RUNWARE_MODEL_SOURCE "
                "to your .env file."
            )

    def _air_for(self, character_name: str, version: int = 1) -> str:
        """Derive a stable AIR from the character name.

        Uses an MD5-based 6-digit numeric ID so the same character always maps
        to the same model entry on Runware. Format: <source>:<id>@<version>
        """
        digest = hashlib.md5(character_name.lower().encode()).hexdigest()
        model_id = int(digest[:8], 16) % 900000 + 100000  # always 6 digits
        return f"{self._source}:{model_id}@{version}"

    def _file_hash(self, path: Path) -> str:
        """SHA-256 checksum used as uniqueIdentifier — Runware expects 64 chars."""
        h = hashlib.sha256()
        with path.open("rb") as f:
            for chunk in iter(lambda: f.read(65536), b""):
                h.update(chunk)
        return h.hexdigest()

    def _get_public_url(self, weights_path: Path, download_url: Optional[str]) -> str:
        """Return a publicly accessible URL Runware can fetch the weights from.

        Replicate training outputs a .tar — Runware only accepts .safetensors, so we
        can't use that URL directly. Upload the already-extracted local .safetensors
        to S3-compatible storage (preferred) or Fal (fallback) to get a public URL.
        """
        is_tar = download_url and (
            download_url.endswith(".tar")
            or "tar" in download_url.split("?")[0].split("/")[-1]
        )
        if download_url and not is_tar:
            return download_url

        if settings.S3_ENDPOINT_URL and settings.S3_ACCESS_KEY_ID:
            key = f"lora/{weights_path.stem}/{weights_path.name}"
            return S3StorageClient().upload_and_presign(weights_path, key)

        try:
            import fal_client
            return fal_client.upload_file(str(weights_path))
        except Exception:
            pass

        raise RuntimeError(
            "Cannot obtain a public URL for Runware upload. "
            "Configure S3 storage (S3_ENDPOINT_URL etc.) or FAL_API_KEY in your .env file."
        )

    async def _upload_async(self, payload: "IUploadModelLora") -> str:
        from runware import Runware
        runware = Runware(api_key=self._api_key)
        await runware.connect()
        result = await runware.modelUpload(payload)
        if not result:
            raise RuntimeError("Runware model upload returned no response.")
        if self._verbose:
            _console.print(f"[dim]  Runware response: {result}[/dim]")
        # SDK returns a list of status dicts (one per unique status seen during upload).
        # Find the ready entry — it carries the final AIR.
        ready = next((r for r in result if r.get("status") == "ready"), None)
        if ready is None:
            statuses = [r.get("status") for r in result]
            raise RuntimeError(f"Runware model upload did not reach ready state. Statuses received: {statuses}")
        return ready["air"]

    def upload(
        self,
        weights_path: Path,
        character_name: str,
        *,
        trigger_word: Optional[str] = None,
        download_url: Optional[str] = None,
        lora_version: int = 1,
    ) -> str:
        """Register the LoRA with Runware and return its AIR.

        Args:
            weights_path: Local .safetensors file (used for hash + fallback upload).
            character_name: Display name stored in Runware's model explorer.
            trigger_word: LoRA activation token, stored as positiveTriggerWords.
            download_url: Public URL Runware fetches weights from. Passed
                automatically by run_training() from the training provider output.
                If absent, S3-compatible storage or fal_client is used as fallback.
            lora_version: AIR version slot (@N). Same version overwrites in-place;
                increment to create a new parallel slot while keeping the old one.
        """
        from runware import IUploadModelLora

        air = self._air_for(character_name, version=lora_version)
        _console.print("[dim]  Uploading weights to staging storage…[/dim]")
        public_url = self._get_public_url(weights_path, download_url)
        _console.print("[dim]  Submitting to Runware…[/dim]")

        if self._verbose:
            _console.print(f"[dim]  Runware modelUpload: air={air}, url={public_url[:80]}…[/dim]")

        payload = IUploadModelLora(
            air=air,
            architecture=settings.RUNWARE_LORA_ARCHITECTURE,
            name=character_name,
            downloadURL=public_url,
            uniqueIdentifier=self._file_hash(weights_path),
            version=f"{lora_version}.0",
            format="safetensors",
            private=True,
            tags=None,
            defaultWeight=settings.CHARACTER_LORA_WEIGHT,
            positiveTriggerWords=trigger_word,
            shortDescription=f"Character LoRA for {character_name} — loracraft",
        )

        return asyncio.run(self._upload_async(payload))
