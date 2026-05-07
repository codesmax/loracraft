from __future__ import annotations

import json
from pathlib import Path
from typing import Optional

from .config import settings
from .models import Registry, RegistryEntry


def _load() -> Registry:
    path = settings.REGISTRY_FILE
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        return Registry()
    return Registry.model_validate_json(path.read_text())


def _save(registry: Registry) -> None:
    settings.REGISTRY_FILE.write_text(
        registry.model_dump_json(indent=2)
    )


def all_characters() -> list[RegistryEntry]:
    return _load().characters


def get_character(name: str) -> Optional[RegistryEntry]:
    for entry in _load().characters:
        if entry.name.lower() == name.lower():
            return entry
    return None


def register(entry: RegistryEntry) -> None:
    """Add or replace a character entry by name."""
    registry = _load()
    registry.characters = [c for c in registry.characters if c.name.lower() != entry.name.lower()]
    registry.characters.append(entry)
    _save(registry)


def update(name: str, **kwargs) -> RegistryEntry:
    """Patch specific fields on an existing entry. Raises KeyError if not found."""
    registry = _load()
    for i, entry in enumerate(registry.characters):
        if entry.name.lower() == name.lower():
            updated = entry.model_copy(update=kwargs)
            registry.characters[i] = updated
            _save(registry)
            return updated
    raise KeyError(f"Character '{name}' not found in registry.")


def character_dir(name: str) -> Path:
    return settings.CHARACTERS_DIR / name.lower().replace(" ", "_")
