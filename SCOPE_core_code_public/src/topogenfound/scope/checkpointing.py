from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
import os
from pathlib import Path
from typing import Mapping

import torch


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        while True:
            chunk = handle.read(1024 * 1024)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


def _atomic_write_json(path: Path, payload: Mapping[str, object]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    with temporary.open("w", encoding="utf-8") as handle:
        json.dump(
            dict(payload),
            handle,
            sort_keys=True,
            separators=(",", ":"),
            allow_nan=False,
        )
        handle.write("\n")
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(temporary, path)


@dataclass(frozen=True)
class PeriodicCheckpointConfig:
    enabled: bool = False
    interval_steps: int = 50

    def __post_init__(self) -> None:
        if self.interval_steps < 1:
            raise ValueError("interval_steps must be positive")


class PeriodicCheckpointManager:
    def __init__(
        self,
        directory: Path,
        *,
        config: PeriodicCheckpointConfig,
    ) -> None:
        self.directory = Path(directory)
        self.config = config

    @property
    def latest_manifest_path(self) -> Path:
        return self.directory / "latest_checkpoint.json"

    def should_checkpoint(self, step: int) -> bool:
        return (
            self.config.enabled
            and int(step) > 0
            and int(step) % self.config.interval_steps == 0
        )

    def checkpoint_path(self, step: int) -> Path:
        if int(step) < 1:
            raise ValueError("checkpoint step must be positive")
        return self.directory / f"checkpoint_step_{int(step):04d}.pt"

    def save(
        self,
        *,
        step: int,
        payload: Mapping[str, object],
    ) -> Path:
        if not self.should_checkpoint(step):
            raise ValueError("save called for a non-checkpoint step")
        destination = self.checkpoint_path(step)
        if destination.exists():
            raise FileExistsError(
                f"immutable periodic checkpoint already exists: {destination}"
            )
        destination.parent.mkdir(parents=True, exist_ok=True)
        temporary = destination.with_suffix(destination.suffix + ".tmp")
        with temporary.open("wb") as handle:
            torch.save(dict(payload), handle)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, destination)
        digest = sha256_file(destination)
        _atomic_write_json(
            self.latest_manifest_path,
            {
                "path": str(destination),
                "sha256": digest,
                "step": int(step),
            },
        )
        return destination
