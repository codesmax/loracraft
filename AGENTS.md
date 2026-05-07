# AGENTS.md — loracraft

Technical reference for AI coding agents working on this codebase.

## What This Is

`loracraft` is a Python CLI that automates a character LoRA training pipeline for kids' storybook illustration. It generates training images via Runware (FLUX.1-dev + Flux.1 Kontext), trains via Replicate or Fal.ai, and uploads the resulting weights to Runware for inference.

At inference time: `character LoRA (~0.70) + style LoRA (~0.85)` → consistent illustrated character in any style.

## Running Commands

```bash
uv run loracraft --help
uv run loracraft create-character --config characters/luna.yaml
uv run loracraft generate-reference --config characters/luna.yaml
uv run loracraft train luna --provider replicate --steps 1000 --rank 16
uv run loracraft training-status luna --watch
uv run loracraft upload-lora luna
uv run loracraft list-characters
uv run loracraft test-character luna --scenes 3 --style-lora civitai:512147@1271855
```

## Directory Structure

```
loracraft/
  cli.py              Click command group — 7 commands
  config.py           Settings from env vars (single Settings class, settings singleton)
  models.py           Pydantic models: CharacterConfig, TrainingConfig, TrainingJob,
                      RegistryEntry, Registry
  registry.py         JSON registry CRUD (characters/registry.json)
  clients/
    image_gen.py      ImageGenClient ABC + RunwareClient (Runware SDK, WebSocket, asyncio)
    training.py       LoRATrainingClient ABC + ReplicateTrainingClient + FalTrainingClient
                      + make_training_client() factory
    storage.py        LoRAStorageClient ABC + LocalStorageClient + S3StorageClient
                      + RunwareStorageClient
  pipeline/
    crop.py           auto_crop_sheet() — PIL+numpy white-BG panel detection
    generate.py       Reference + training image generation, prompt construction,
                      caption writing
    review.py         Rich-based review gate UI, system viewer open, retry prompts
    train.py          run_training() orchestrator, generate_test_scenes()

characters/
  registry.json       Auto-managed registry
  <name>/             One directory per character
    character.yaml    Persisted CharacterConfig
    reference.png     Reference image
    training/         *.png + *.txt caption pairs submitted for training
    lora/             Downloaded .safetensors weights
    test/             Test scene outputs
```

## Key Design Decisions

**Training provider abstraction (`clients/training.py`)**
`LoRATrainingClient` ABC with `submit_training_job()` + `poll_job()`. Both Replicate and Fal implemented. Switch via `--provider` flag or `TRAINING_PROVIDER` env var. Add new providers by subclassing and registering in `make_training_client()`.

**Storage abstraction (`clients/storage.py`)**
`LoRAStorageClient` ABC with `upload(weights_path, character_name, *, trigger_word, download_url)`. `LocalStorageClient` always runs first (downloads weights). `RunwareStorageClient` uploads to Runware. Add new hosts by subclassing.

**Runware model upload flow**
Runware downloads weights from a public URL — there is no direct file upload. Upload uses the Runware Python SDK (`modelUpload()` over WebSocket), which awaits the full pipeline until `status=ready`. `download_url` is passed from the training provider output. If the training URL is a `.tar` (Replicate), the `.safetensors` is extracted locally and staged to S3-compatible storage to obtain a public URL; direct `.safetensors` URLs (Fal) are passed as-is. Fal is used as a fallback if S3 is not configured. The SDK's `modelUpload()` returns `list[dict]` (one entry per unique status seen). Find the `{"status": "ready"}` dict and read its `"air"` key.

**AIR generation**
`RunwareStorageClient._air_for(name)` derives a stable 6-digit ID via MD5 hash of character name. Format: `<RUNWARE_MODEL_SOURCE>:<id>@1`. Deterministic — re-training the same character updates the same Runware model entry.

**Parallel inference (`clients/image_gen.py`)**
`RunwareClient.generate_batch()` connects once to the Runware SDK and processes requests in chunks of 3 (`chunk_size=3`) using `asyncio.gather(..., return_exceptions=True)`. Each request is wrapped in `_infer()` which catches `RunwareAPIError` and `Exception` and returns `[]` on failure (graceful degradation — missing slots are skipped, not fatal). Chunking prevents WebSocket timeout on large batches.

**Selective training image regeneration**
`generate_training_images()` accepts `indices: Optional[list[int]]` (1-based slot numbers). When provided, only those slots are regenerated; existing images for other slots are left unchanged. Exposed via `[s]elect` at Gate 2 in `create-character`.

**Style-neutral training images**
Training images are generated against vanilla FLUX.1-dev with NO style LoRA applied. Style LoRAs are applied only at inference. This keeps the character LoRA style-agnostic and compatible with all style LoRAs. Do not change this behaviour.

**Reference image**
A single 1024×1536 portrait (full body, front view) is generated first and used as the identity anchor for all Kontext training image calls.

**Caption files**
Each training image has a matching `.txt` caption: `{trigger_word}, {char_description}, {pose_desc}`. These are consumed by both training providers when `autocaption=False`.

**Character outfit strategy**
Training outfits are intentionally simple and minimal (plain solid garments, no accessories). Complex or distinctive outfits get encoded by the LoRA and resist override at inference. Simple clothing = maximum flexibility to dress the character for any setting via prompt.

## Provider Notes

**Runware**
- Inference and model upload only. No training API.
- Uses the Runware Python SDK (WebSocket-based) for both inference (`imageInference`) and model upload (`modelUpload`).
- FLUX.1-dev model ID: configure `RUNWARE_FLUX_MODEL_ID` (default `runware:101@1`).
- Kontext model ID: configure `RUNWARE_KONTEXT_MODEL_ID` (default `runware:106@1`).
- Model upload requires `RUNWARE_MODEL_SOURCE` — create at app.runware.ai → Models → Sources.

**Replicate**
- Trainer: `ostris/flux-dev-lora-trainer` (latest version fetched at runtime).
- Rank configurable (16–32 recommended for characters). ~$1.85–$2.75/run, ~20–30 min.
- Training output is a `.tar` containing `lora.safetensors`. `LocalStorageClient.download()` detects and extracts it automatically.

**Fal.ai**
- Trainer: `fal-ai/flux-lora-fast-training`. Fixed rank. ~$2/run, ~5–15 min.
- `is_style=False`, `create_masks=True` (subject-focused loss).
- Fal's status API returns typed class instances (`Queued`, `InProgress`, `Completed`) — use `isinstance()`, not string attribute comparison.
- Also used as fallback file host for Runware upload when S3 is not configured.

## Adding a New Training Provider

1. Subclass `LoRATrainingClient` in `clients/training.py`.
2. Implement `submit_training_job()` and `poll_job()`.
3. Add a branch in `make_training_client()`.
4. Add the provider name to the Click `Choice` in `cli.py`.
5. Add any new env vars to `config.py` and `.env.example`.

## Adding a New CLI Command

1. Define a `@cli.command()` function in `cli.py`.
2. Import pipeline modules as needed — all imports inside the command function body (lazy) to keep startup fast.
3. Use `reg.get_character()` / `reg.update()` for registry access.
4. Follow the review gate pattern from `pipeline/review.py` for any human-in-the-loop steps.

## Character Cast

10 pre-designed characters in `characters/`. Each has a YAML config and unique trigger word.

| Name   | Gender | Age  | Trigger |
|--------|--------|------|---------|
| Pip    | F      | 2–4  | VFPZ    |
| Leo    | M      | 2–4  | LFPZ    |
| Maya   | F      | 5–7  | BWPL    |
| Finn   | M      | 5–7  | FNKZ    |
| Luna   | F      | 8–10 | ZNKL    |
| Kai    | M      | 8–10 | KXQM    |
| Zara   | F      | 11–13| ZRFQ    |
| Eli    | M      | 11–13| ELBQ    |
| Nadia  | F      | 14–17| NDVX    |
| Soren  | M      | 14–17| SVNX    |

All characters have ambiguous mixed-ancestry appearance and minimal clothing for maximum inference flexibility.
