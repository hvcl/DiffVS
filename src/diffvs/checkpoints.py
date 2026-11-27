"""Resolve local/Hugging Face checkpoints without downloading unrelated stages."""
from __future__ import annotations

import json
from pathlib import Path, PurePosixPath

from huggingface_hub import snapshot_download


def resolve_checkpoint(value: str) -> Path:
    if not value.startswith("hf://"):
        return Path(value)
    parts = value[5:].split("/")
    if len(parts) < 3 or any(p in ("", ".", "..") for p in parts):
        raise ValueError("Use hf://OWNER/REPO/SUBFOLDER (for example orion/stage2).")
    repo_id = "/".join(parts[:2])
    subfolder = PurePosixPath(*parts[2:]).as_posix()
    root = snapshot_download(
        repo_id=repo_id,
        allow_patterns=[f"{subfolder}/unet/*", f"{subfolder}/markers.json",
                        f"{subfolder}/conditioning.json", f"{subfolder}/marker_encoder.pt"],
    )
    return Path(root) / subfolder


def is_class_embedding_checkpoint(path: Path) -> bool:
    config = json.loads((path / "unet" / "config.json").read_text())
    return config.get("class_embed_type") == "projection"
