"""Portable and explicit PyTorch checkpoint persistence."""

from __future__ import annotations

from collections.abc import Mapping
from io import BytesIO
from pathlib import Path
from typing import Any

import torch


def _load_checkpoint_handle(
    checkpoint_handle: Any,
    *,
    map_location: str | torch.device,
) -> dict[str, Any]:
    payload = torch.load(
        checkpoint_handle,
        map_location=map_location,
        weights_only=True,
    )
    if not isinstance(payload, dict):
        raise ValueError("checkpoint root must be a mapping")
    return payload


def save_checkpoint(payload: Mapping[str, Any], path: Path) -> None:
    """Save a mapping through a Python-owned handle for Unicode-safe paths."""

    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    with destination.open("wb") as checkpoint_handle:
        torch.save(dict(payload), checkpoint_handle)


def load_checkpoint(
    path: Path, *, map_location: str | torch.device = "cpu"
) -> dict[str, Any]:
    """Load a trusted project checkpoint onto an explicitly selected device."""

    with Path(path).open("rb") as checkpoint_handle:
        return _load_checkpoint_handle(
            checkpoint_handle,
            map_location=map_location,
        )


def load_checkpoint_bytes(
    payload: bytes, *, map_location: str | torch.device = "cpu"
) -> dict[str, Any]:
    """Load one immutable checkpoint byte snapshot with safe PyTorch settings."""

    with BytesIO(payload) as checkpoint_handle:
        return _load_checkpoint_handle(
            checkpoint_handle,
            map_location=map_location,
        )
