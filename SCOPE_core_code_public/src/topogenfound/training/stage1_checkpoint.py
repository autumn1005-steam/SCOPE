"""Weights-only-safe Stage-I checkpoints with exact RNG continuation."""

from __future__ import annotations

from collections.abc import Mapping
from contextlib import contextmanager
from dataclasses import asdict, dataclass
from hashlib import sha256
import json
import math
import os
from pathlib import Path
import pickle
import random
import tempfile
from typing import Any, Iterator

import numpy as np
import torch
from torch import Tensor

from topogenfound.stage1_config import Stage1Config
from topogenfound.utils.checkpoint import load_checkpoint_bytes, save_checkpoint


_SCHEMA_VERSION = 1


class CheckpointSchemaError(RuntimeError):
    """Raised when a Stage-I checkpoint pair is incomplete or inconsistent."""


@dataclass(frozen=True)
class Stage1CheckpointPaths:
    """Paths for the tensor payload and its JSON integrity sidecar."""

    tensor_path: Path
    metadata_path: Path

    def __post_init__(self) -> None:
        object.__setattr__(self, "tensor_path", Path(self.tensor_path))
        object.__setattr__(self, "metadata_path", Path(self.metadata_path))
        if self.tensor_path == self.metadata_path:
            raise ValueError("tensor and metadata paths must be different")


@dataclass(frozen=True)
class _CheckpointSnapshot:
    tensor_bytes: bytes
    metadata_bytes: bytes
    tensor_state: dict[str, object]
    metadata: dict[str, object]


@dataclass(frozen=True)
class _PublicationMarker:
    tensor_sha256: str
    metadata_sha256: str
    previous_tensor_sha256: str | None
    previous_metadata_sha256: str | None


def _validate_tensor_tree(value: object, path: str = "root") -> None:
    value_type = type(value)
    if value_type in {Tensor, str, int, float, bool, type(None)}:
        return
    if value_type is dict:
        if any(
            type(key) not in {str, int}
            for key in value
        ):
            raise TypeError(f"{path} keys must be strings or integers")
        for key, child in value.items():
            _validate_tensor_tree(child, f"{path}.{key}")
        return
    if value_type in {list, tuple}:
        for index, child in enumerate(value):
            _validate_tensor_tree(child, f"{path}[{index}]")
        return
    raise TypeError(
        f"unsafe checkpoint value at {path}: {type(value).__name__}"
    )


def _normalize_tensor_tree(value: object, path: str = "root") -> object:
    """Return only exact safe types, flattening container subclasses."""

    value_type = type(value)
    if value_type in {Tensor, str, int, float, bool, type(None)}:
        return value
    if isinstance(value, Tensor):
        raise TypeError(
            f"unsafe checkpoint value at {path}: {value_type.__name__}"
        )
    if isinstance(value, dict):
        normalized: dict[str | int, object] = {}
        for key, child in value.items():
            if isinstance(key, bool) or not isinstance(key, (str, int)):
                raise TypeError(f"{path} keys must be strings or integers")
            normalized_key = str(key) if isinstance(key, str) else int(key)
            normalized[normalized_key] = _normalize_tensor_tree(
                child, f"{path}.{normalized_key}"
            )
        return normalized
    if isinstance(value, list):
        return [
            _normalize_tensor_tree(child, f"{path}[{index}]")
            for index, child in enumerate(value)
        ]
    if isinstance(value, tuple):
        return tuple(
            _normalize_tensor_tree(child, f"{path}[{index}]")
            for index, child in enumerate(value)
        )
    raise TypeError(
        f"unsafe checkpoint value at {path}: {value_type.__name__}"
    )


def _validate_json_tree(value: object, path: str = "root") -> None:
    if value is None or isinstance(value, (str, bool, int)):
        return
    if isinstance(value, float):
        if not math.isfinite(value):
            raise TypeError(f"{path} must contain finite JSON-safe numbers")
        return
    if isinstance(value, dict):
        if any(not isinstance(key, str) for key in value):
            raise TypeError(f"{path} must use string keys in JSON-safe metadata")
        for key, child in value.items():
            _validate_json_tree(child, f"{path}.{key}")
        return
    if isinstance(value, list):
        for index, child in enumerate(value):
            _validate_json_tree(child, f"{path}[{index}]")
        return
    raise TypeError(f"{path} contains non-JSON-safe {type(value).__name__}")


def encode_numpy_rng(
    state: tuple[str, np.ndarray, int, int, float],
) -> dict[str, object]:
    """Encode legacy NumPy RNG state without persisting an ndarray."""

    algorithm, keys, position, has_gauss, cached_gaussian = state
    if not isinstance(keys, np.ndarray):
        raise TypeError("NumPy RNG keys must be an ndarray")
    return {
        "algorithm": str(algorithm),
        "keys": torch.as_tensor(
            keys.astype(np.int64, copy=True), dtype=torch.int64
        ),
        "position": int(position),
        "has_gauss": int(has_gauss),
        "cached_gaussian": float(cached_gaussian),
    }


def decode_numpy_rng(
    payload: Mapping[str, object],
) -> tuple[str, np.ndarray, int, int, float]:
    """Decode the tensor-backed NumPy RNG representation."""

    algorithm = payload.get("algorithm")
    keys = payload.get("keys")
    if not isinstance(algorithm, str) or not isinstance(keys, Tensor):
        raise TypeError("invalid encoded NumPy RNG state")
    return (
        algorithm,
        keys.detach().cpu().numpy().astype(np.uint32),
        int(payload["position"]),
        int(payload["has_gauss"]),
        float(payload["cached_gaussian"]),
    )


def capture_rng_state() -> dict[str, object]:
    """Capture Python, NumPy, and global PyTorch RNG continuation state."""

    cuda_states: list[Tensor] = []
    if torch.cuda.is_available():
        cuda_states = torch.cuda.get_rng_state_all()
    state: dict[str, object] = {
        "python": random.getstate(),
        "numpy": encode_numpy_rng(np.random.get_state()),
        "torch": torch.get_rng_state(),
        "torch_cuda": cuda_states,
    }
    _validate_tensor_tree(state)
    return state


def restore_rng_state(state: Mapping[str, object]) -> None:
    """Restore every RNG captured by :func:`capture_rng_state`."""

    payload = dict(state)
    _validate_tensor_tree(payload)
    python_state = payload.get("python")
    numpy_state = payload.get("numpy")
    torch_state = payload.get("torch")
    cuda_states = payload.get("torch_cuda")
    if not isinstance(python_state, tuple):
        raise TypeError("invalid Python RNG state")
    if not isinstance(numpy_state, dict):
        raise TypeError("invalid NumPy RNG state")
    if not isinstance(torch_state, Tensor):
        raise TypeError("invalid PyTorch RNG state")
    if not isinstance(cuda_states, list) or any(
        not isinstance(item, Tensor) for item in cuda_states
    ):
        raise TypeError("invalid PyTorch CUDA RNG state")

    random.setstate(python_state)
    np.random.set_state(decode_numpy_rng(numpy_state))
    torch.set_rng_state(torch_state.detach().cpu())
    if cuda_states:
        if not torch.cuda.is_available():
            raise RuntimeError("cannot restore CUDA RNG state without CUDA")
        torch.cuda.set_rng_state_all(
            [item.detach().cpu() for item in cuda_states]
        )


def stage1_config_to_primitive_dict(config: Stage1Config) -> dict[str, object]:
    """Convert a Stage-I dataclass tree to validated JSON primitives."""

    if not isinstance(config, Stage1Config):
        raise TypeError("config must be a Stage1Config")
    payload: dict[str, object] = asdict(config)
    _validate_json_tree(payload)
    return payload


def _temporary_path(destination: Path) -> Path:
    destination.parent.mkdir(parents=True, exist_ok=True)
    descriptor, raw_path = tempfile.mkstemp(
        prefix=f".{destination.name}.",
        suffix=".tmp",
        dir=destination.parent,
    )
    os.close(descriptor)
    return Path(raw_path)


def _backup_paths(paths: Stage1CheckpointPaths) -> Stage1CheckpointPaths:
    return Stage1CheckpointPaths(
        paths.tensor_path.with_name(f".{paths.tensor_path.name}.previous"),
        paths.metadata_path.with_name(f".{paths.metadata_path.name}.previous"),
    )


def _lock_path(paths: Stage1CheckpointPaths) -> Path:
    return paths.tensor_path.with_name(f".{paths.tensor_path.name}.lock")


def _publication_marker_path(paths: Stage1CheckpointPaths) -> Path:
    return paths.tensor_path.with_name(f".{paths.tensor_path.name}.publishing")


@contextmanager
def _checkpoint_lock(paths: Stage1CheckpointPaths) -> Iterator[None]:
    lock_path = _lock_path(paths)
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    with lock_path.open("a+b") as handle:
        handle.seek(0, os.SEEK_END)
        if handle.tell() == 0:
            handle.write(b"\0")
            handle.flush()
        handle.seek(0)
        if os.name == "nt":
            import msvcrt

            msvcrt.locking(handle.fileno(), msvcrt.LK_LOCK, 1)
            try:
                yield
            finally:
                handle.seek(0)
                msvcrt.locking(handle.fileno(), msvcrt.LK_UNLCK, 1)
        else:
            import fcntl

            fcntl.flock(handle.fileno(), fcntl.LOCK_EX)
            try:
                yield
            finally:
                fcntl.flock(handle.fileno(), fcntl.LOCK_UN)


def _cleanup_abandoned_temporaries(
    *pairs: Stage1CheckpointPaths,
    extra_destinations: tuple[Path, ...] = (),
) -> None:
    destinations = {
        destination
        for pair in pairs
        for destination in (pair.tensor_path, pair.metadata_path)
    }
    destinations.update(extra_destinations)
    for destination in destinations:
        pattern = f".{destination.name}.*.tmp"
        for candidate in destination.parent.glob(pattern):
            try:
                if candidate.is_file():
                    candidate.unlink()
            except FileNotFoundError:
                pass


def _write_bytes(path: Path, payload: bytes) -> None:
    with path.open("wb") as handle:
        handle.write(payload)
        handle.flush()
        os.fsync(handle.fileno())


def _publish_pair_bytes(
    paths: Stage1CheckpointPaths,
    tensor_bytes: bytes,
    metadata_bytes: bytes,
) -> None:
    tensor_temporary = _temporary_path(paths.tensor_path)
    metadata_temporary = _temporary_path(paths.metadata_path)
    try:
        _write_bytes(tensor_temporary, tensor_bytes)
        _write_bytes(metadata_temporary, metadata_bytes)
        os.replace(tensor_temporary, paths.tensor_path)
        os.replace(metadata_temporary, paths.metadata_path)
    finally:
        tensor_temporary.unlink(missing_ok=True)
        metadata_temporary.unlink(missing_ok=True)


def _write_publication_marker(
    paths: Stage1CheckpointPaths,
    tensor_bytes: bytes,
    metadata_bytes: bytes,
    previous: _CheckpointSnapshot | None,
) -> None:
    marker_path = _publication_marker_path(paths)
    marker_temporary = _temporary_path(marker_path)
    marker_payload = json.dumps(
        {
            "metadata_sha256": sha256(metadata_bytes).hexdigest(),
            "previous_metadata_sha256": (
                sha256(previous.metadata_bytes).hexdigest()
                if previous is not None
                else None
            ),
            "previous_tensor_sha256": (
                sha256(previous.tensor_bytes).hexdigest()
                if previous is not None
                else None
            ),
            "schema_version": _SCHEMA_VERSION,
            "tensor_sha256": sha256(tensor_bytes).hexdigest(),
        },
        sort_keys=True,
    ).encode("utf-8")
    try:
        _write_bytes(marker_temporary, marker_payload)
        os.replace(marker_temporary, marker_path)
    finally:
        marker_temporary.unlink(missing_ok=True)


def _read_publication_marker(
    paths: Stage1CheckpointPaths,
) -> _PublicationMarker | None:
    marker_path = _publication_marker_path(paths)
    try:
        payload: Any = json.loads(marker_path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError):
        return None
    if not isinstance(payload, dict) or set(payload) != {
        "metadata_sha256",
        "previous_metadata_sha256",
        "previous_tensor_sha256",
        "schema_version",
        "tensor_sha256",
    }:
        return None
    if payload["schema_version"] != _SCHEMA_VERSION or isinstance(
        payload["schema_version"], bool
    ):
        return None
    tensor_digest = payload["tensor_sha256"]
    metadata_digest = payload["metadata_sha256"]
    previous_tensor_digest = payload["previous_tensor_sha256"]
    previous_metadata_digest = payload["previous_metadata_sha256"]
    if not all(
        isinstance(digest, str)
        and len(digest) == 64
        and all(character in "0123456789abcdef" for character in digest)
        for digest in (tensor_digest, metadata_digest)
    ):
        return None
    if (previous_tensor_digest is None) != (previous_metadata_digest is None):
        return None
    if previous_tensor_digest is not None and not all(
        isinstance(digest, str)
        and len(digest) == 64
        and all(character in "0123456789abcdef" for character in digest)
        for digest in (previous_tensor_digest, previous_metadata_digest)
    ):
        return None
    return _PublicationMarker(
        tensor_sha256=tensor_digest,
        metadata_sha256=metadata_digest,
        previous_tensor_sha256=previous_tensor_digest,
        previous_metadata_sha256=previous_metadata_digest,
    )


def _publication_marker_matches_torn_pair(
    paths: Stage1CheckpointPaths,
    marker: _PublicationMarker,
    previous: _CheckpointSnapshot,
) -> bool:
    if marker.previous_tensor_sha256 is None:
        return False
    if (
        sha256(previous.tensor_bytes).hexdigest()
        != marker.previous_tensor_sha256
        or sha256(previous.metadata_bytes).hexdigest()
        != marker.previous_metadata_sha256
    ):
        return False
    try:
        active_tensor_bytes = paths.tensor_path.read_bytes()
        active_metadata_bytes = paths.metadata_path.read_bytes()
    except OSError:
        return False
    return (
        sha256(active_tensor_bytes).hexdigest() == marker.tensor_sha256
        and active_metadata_bytes == previous.metadata_bytes
    )


def _publication_marker_allows_initial_retry(
    paths: Stage1CheckpointPaths,
    backup: Stage1CheckpointPaths,
    marker: _PublicationMarker,
) -> bool:
    if (
        marker.previous_tensor_sha256 is not None
        or marker.previous_metadata_sha256 is not None
        or backup.tensor_path.exists()
        or backup.metadata_path.exists()
    ):
        return False
    try:
        paths.metadata_path.read_bytes()
    except FileNotFoundError:
        pass
    except OSError:
        return False
    else:
        return False
    try:
        tensor_bytes = paths.tensor_path.read_bytes()
    except FileNotFoundError:
        return True
    except OSError:
        return False
    return sha256(tensor_bytes).hexdigest() == marker.tensor_sha256


def _remove_publication_marker(paths: Stage1CheckpointPaths) -> None:
    _publication_marker_path(paths).unlink(missing_ok=True)


def _encode_pair(
    paths: Stage1CheckpointPaths,
    tensor_payload: dict[str, object],
    metadata_payload: dict[str, object],
) -> tuple[bytes, bytes]:
    tensor_temporary = _temporary_path(paths.tensor_path)
    try:
        save_checkpoint(tensor_payload, tensor_temporary)
        tensor_bytes = tensor_temporary.read_bytes()
    finally:
        tensor_temporary.unlink(missing_ok=True)
    tensor_digest = sha256(tensor_bytes).hexdigest()
    if "tensor_file_sha256" in metadata_payload:
        supplied_alias = metadata_payload["tensor_file_sha256"]
        if supplied_alias not in {"", tensor_digest}:
            raise ValueError("tensor_file_sha256 differs from encoded tensor payload")
        metadata_payload = {**metadata_payload, "tensor_file_sha256": tensor_digest}
    sidecar = {
        **metadata_payload,
        "checkpoint_sha256": tensor_digest,
        "schema_version": _SCHEMA_VERSION,
    }
    _validate_json_tree(sidecar)
    metadata_bytes = (
        json.dumps(
            sidecar,
            indent=2,
            sort_keys=True,
            allow_nan=False,
        )
        + "\n"
    ).encode("utf-8")
    return tensor_bytes, metadata_bytes


def _decode_metadata(metadata_bytes: bytes) -> dict[str, object]:
    try:
        payload: Any = json.loads(metadata_bytes.decode("utf-8"))
    except (UnicodeError, json.JSONDecodeError) as error:
        raise CheckpointSchemaError("invalid checkpoint metadata") from error
    if not isinstance(payload, dict):
        raise CheckpointSchemaError("checkpoint metadata root must be a mapping")
    try:
        _validate_json_tree(payload)
    except TypeError as error:
        raise CheckpointSchemaError("invalid checkpoint metadata schema") from error
    schema_version = payload.get("schema_version")
    if (
        not isinstance(schema_version, int)
        or isinstance(schema_version, bool)
        or schema_version != _SCHEMA_VERSION
    ):
        raise CheckpointSchemaError("unsupported checkpoint schema version")
    return payload


def _load_snapshot(
    paths: Stage1CheckpointPaths,
    *,
    map_location: str | torch.device,
) -> _CheckpointSnapshot:
    try:
        tensor_bytes = paths.tensor_path.read_bytes()
        metadata_bytes = paths.metadata_path.read_bytes()
    except OSError as error:
        raise CheckpointSchemaError("incomplete checkpoint pair") from error
    metadata = _decode_metadata(metadata_bytes)
    actual_digest = sha256(tensor_bytes).hexdigest()
    if metadata.get("checkpoint_sha256") != actual_digest:
        raise CheckpointSchemaError("checkpoint hash mismatch")
    try:
        tensor_state = load_checkpoint_bytes(
            tensor_bytes,
            map_location=map_location,
        )
        _validate_tensor_tree(tensor_state)
    except (
        OSError,
        RuntimeError,
        TypeError,
        ValueError,
        EOFError,
        pickle.UnpicklingError,
    ) as error:
        raise CheckpointSchemaError("invalid checkpoint tensor schema") from error
    return _CheckpointSnapshot(
        tensor_bytes=tensor_bytes,
        metadata_bytes=metadata_bytes,
        tensor_state=tensor_state,
        metadata=metadata,
    )


def save_stage1_checkpoint(
    paths: Stage1CheckpointPaths,
    *,
    tensor_state: Mapping[str, object],
    metadata: Mapping[str, object],
) -> None:
    """Validate and atomically replace a Stage-I PT/JSON checkpoint pair."""

    tensor_payload = _normalize_tensor_tree(dict(tensor_state))
    if not isinstance(tensor_payload, dict):
        raise TypeError("tensor state root must be a mapping")
    metadata_payload = dict(metadata)
    _validate_tensor_tree(tensor_payload)
    _validate_json_tree(metadata_payload)

    backup = _backup_paths(paths)
    with _checkpoint_lock(paths):
        _cleanup_abandoned_temporaries(
            paths,
            backup,
            extra_destinations=(_publication_marker_path(paths),),
        )
        tensor_bytes, metadata_bytes = _encode_pair(
            paths,
            tensor_payload,
            metadata_payload,
        )
        try:
            previous = _load_snapshot(paths, map_location="cpu")
        except CheckpointSchemaError as active_error:
            active_exists = paths.tensor_path.exists() or paths.metadata_path.exists()
            marker = _read_publication_marker(paths)
            try:
                previous = _load_snapshot(backup, map_location="cpu")
            except CheckpointSchemaError:
                if marker is not None and _publication_marker_allows_initial_retry(
                    paths, backup, marker
                ):
                    paths.tensor_path.unlink(missing_ok=True)
                    paths.metadata_path.unlink(missing_ok=True)
                    _remove_publication_marker(paths)
                    previous = None
                elif active_exists:
                    raise active_error
                else:
                    previous = None
            else:
                if active_exists and (
                    marker is None
                    or not _publication_marker_matches_torn_pair(
                        paths, marker, previous
                    )
                ):
                    raise active_error
                _publish_pair_bytes(
                    paths,
                    previous.tensor_bytes,
                    previous.metadata_bytes,
                )
                _remove_publication_marker(paths)
        else:
            _remove_publication_marker(paths)
        if previous is not None:
            _publish_pair_bytes(
                backup,
                previous.tensor_bytes,
                previous.metadata_bytes,
            )
        _write_publication_marker(
            paths,
            tensor_bytes,
            metadata_bytes,
            previous,
        )
        try:
            _publish_pair_bytes(paths, tensor_bytes, metadata_bytes)
        except OSError:
            if previous is not None:
                try:
                    _publish_pair_bytes(
                        paths,
                        previous.tensor_bytes,
                        previous.metadata_bytes,
                    )
                except OSError as rollback_error:
                    raise CheckpointSchemaError(
                        "checkpoint publication and rollback failed"
                    ) from rollback_error
                _remove_publication_marker(paths)
            raise
        else:
            _remove_publication_marker(paths)


def load_stage1_checkpoint(
    paths: Stage1CheckpointPaths,
    *,
    map_location: str | torch.device = "cpu",
) -> tuple[dict[str, object], dict[str, object]]:
    """Verify a checkpoint pair before a weights-only tensor load."""

    backup = _backup_paths(paths)
    with _checkpoint_lock(paths):
        _cleanup_abandoned_temporaries(
            paths,
            backup,
            extra_destinations=(_publication_marker_path(paths),),
        )
        try:
            snapshot = _load_snapshot(paths, map_location=map_location)
        except CheckpointSchemaError as active_error:
            marker = _read_publication_marker(paths)
            if marker is None:
                raise active_error
            try:
                snapshot = _load_snapshot(backup, map_location=map_location)
            except CheckpointSchemaError:
                raise active_error
            if not _publication_marker_matches_torn_pair(
                paths, marker, snapshot
            ):
                raise active_error
            try:
                _publish_pair_bytes(
                    paths,
                    snapshot.tensor_bytes,
                    snapshot.metadata_bytes,
                )
            except OSError:
                pass
            else:
                _remove_publication_marker(paths)
        else:
            _remove_publication_marker(paths)
        return snapshot.tensor_state, snapshot.metadata
