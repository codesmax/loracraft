"""Image generation client abstraction.

RunwareClient uses the official Runware Python SDK (WebSocket) for reliable
async inference. The sync generate() interface is preserved for the pipeline;
generate_batch() exposes parallel inference over a single connection.
"""

from __future__ import annotations

import asyncio
import base64
import json
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Optional

from rich.console import Console

from ..config import settings

_console = Console()


class ImageGenClient(ABC):
    @abstractmethod
    def generate(
        self,
        prompt: str,
        *,
        negative_prompt: str = "",
        width: int = 1024,
        height: int = 1024,
        num_images: int = 1,
        steps: int = 28,
        cfg_scale: float = 3.5,
        seed: Optional[int] = None,
        model: Optional[str] = None,
        lora: Optional[list[dict]] = None,
        input_image: Optional[str] = None,
        strength: Optional[float] = None,
        control_net: Optional[list[dict]] = None,
        reference_images: Optional[list[str]] = None,
        kontext_guidance_end: Optional[int] = None,
    ) -> list[bytes]:
        """Generate images and return raw PNG bytes for each result."""


class RunwareClient(ImageGenClient):
    """Runware image generation via the official Python SDK (WebSocket).

    generate()       — sync, single request (reference image, test scenes)
    generate_batch() — sync, multiple requests in parallel over one connection
                       (training image generation)
    """

    def __init__(
        self,
        api_key: Optional[str] = None,
        model_id: Optional[str] = None,
        verbose: bool = False,
    ):
        self._api_key = api_key or settings.RUNWARE_API_KEY
        self._model_id = model_id or settings.RUNWARE_FLUX_MODEL_ID
        self._verbose = verbose
        if not self._api_key:
            raise ValueError("RUNWARE_API_KEY is not set. Add it to your .env file.")

    def _build_request(
        self,
        prompt: str,
        *,
        negative_prompt: str = "",
        width: int = 1024,
        height: int = 1024,
        num_images: int = 1,
        steps: int = 28,
        cfg_scale: float = 3.5,
        seed: Optional[int] = None,
        model: Optional[str] = None,
        lora: Optional[list[dict]] = None,
        input_image: Optional[str] = None,
        strength: Optional[float] = None,
        reference_images: Optional[list[str]] = None,
        kontext_guidance_end: Optional[int] = None,
    ) -> "IImageInference":
        from runware import IAdvancedFeatures, IFluxKontext, IImageInference, ILora

        lora_objects = [ILora(model=l["model"], weight=l["weight"]) for l in lora] if lora else None

        advanced_features = None
        if kontext_guidance_end is not None:
            advanced_features = IAdvancedFeatures(
                fluxKontext=IFluxKontext(guidanceEndStepPercentage=kontext_guidance_end)
            )

        return IImageInference(
            model=model or self._model_id,
            positivePrompt=prompt,
            negativePrompt=negative_prompt or None,
            width=width,
            height=height,
            numberResults=num_images,
            outputType="base64Data",
            outputFormat="PNG",
            steps=steps,
            CFGScale=cfg_scale,
            seed=seed,
            lora=lora_objects,
            seedImage=input_image,
            strength=strength,
            referenceImages=reference_images,
            advancedFeatures=advanced_features,
            controlNet=None,
            lycoris=None,
            embeddings=None,
            ipAdapters=None,
            extraArgs=None,
        )

    async def _infer(self, runware: "Runware", request: "IImageInference") -> list[bytes]:
        from runware import RunwareAPIError

        if self._verbose:
            _console.print("[bold cyan]▶ Runware request:[/bold cyan]")
            _console.print(json.dumps({
                "model": request.model,
                "positivePrompt": request.positivePrompt,
                "negativePrompt": request.negativePrompt,
                "width": request.width,
                "height": request.height,
                "steps": request.steps,
                "CFGScale": request.CFGScale,
                "seed": request.seed,
                "lora": [{"model": l.model, "weight": l.weight} for l in (request.lora or [])],
                "referenceImages": f"[{len(request.referenceImages)} data URI(s)]" if request.referenceImages else None,
                "advancedFeatures": str(request.advancedFeatures) if request.advancedFeatures else None,
            }, indent=2))

        try:
            results = await runware.imageInference(request) or []
            if self._verbose:
                _console.print(f"[bold cyan]◀ Runware response:[/bold cyan] {len(results)} image(s)")
            return [base64.b64decode(img.imageBase64Data) for img in results if img.imageBase64Data]
        except RunwareAPIError as e:
            _console.print(f"[yellow]  Runware API error: {e.code} — {e}[/yellow]")
            return []
        except Exception as e:
            _console.print(f"[yellow]  Runware inference error: {e}[/yellow]")
            return []

    async def _run_single(self, prompt: str, **kwargs) -> list[bytes]:
        from runware import Runware
        runware = Runware(api_key=self._api_key)
        await runware.connect()
        return await self._infer(runware, self._build_request(prompt, **kwargs))

    async def _run_batch(self, requests: list[dict], chunk_size: int = 3) -> list[list[bytes]]:
        from runware import Runware
        runware = Runware(api_key=self._api_key)
        await runware.connect()
        results: list[list[bytes]] = []
        for i in range(0, len(requests), chunk_size):
            chunk = requests[i : i + chunk_size]
            tasks = [self._infer(runware, self._build_request(**kw)) for kw in chunk]
            chunk_results = await asyncio.gather(*tasks, return_exceptions=True)
            for r in chunk_results:
                if isinstance(r, BaseException):
                    _console.print(f"[yellow]  Runware inference error: {r}[/yellow]")
                    results.append([])
                else:
                    results.append(r)
        return results

    def generate(
        self,
        prompt: str,
        *,
        negative_prompt: str = "",
        width: int = 1024,
        height: int = 1024,
        num_images: int = 1,
        steps: int = 28,
        cfg_scale: float = 3.5,
        seed: Optional[int] = None,
        model: Optional[str] = None,
        lora: Optional[list[dict]] = None,
        input_image: Optional[str] = None,
        strength: Optional[float] = None,
        control_net: Optional[list[dict]] = None,
        reference_images: Optional[list[str]] = None,
        kontext_guidance_end: Optional[int] = None,
    ) -> list[bytes]:
        return asyncio.run(
            self._run_single(
                prompt,
                negative_prompt=negative_prompt,
                width=width,
                height=height,
                num_images=num_images,
                steps=steps,
                cfg_scale=cfg_scale,
                seed=seed,
                model=model,
                lora=lora,
                input_image=input_image,
                strength=strength,
                reference_images=reference_images,
                kontext_guidance_end=kontext_guidance_end,
            )
        )

    def generate_batch(self, requests: list[dict]) -> list[list[bytes]]:
        """Run multiple imageInference requests concurrently over one connection.

        Each dict uses the same kwargs as generate(), minus control_net.
        Results are returned in the same order as inputs.
        """
        return asyncio.run(self._run_batch(requests))

    @staticmethod
    def save_image(data: bytes, dest: Path) -> Path:
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(data)
        return dest
