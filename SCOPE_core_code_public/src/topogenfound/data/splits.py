"""Deterministic, hash-verified graph dataset partitions.

Source project: TopSHD.
Source path: audited train/validation/test split concepts documented in
docs/CODEBASE_MAPPING.md.
Source snapshot: 465AF893F78BCFBFF0374A79F53D09DD2EF58612BF666AA9E40A2D60763DFB58.
Reuse status: reimplemented.
Modifications: literal partition sizes, local RNG isolation, canonical SHA256,
and tamper-checked JSON persistence.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from hashlib import sha256
import json
from pathlib import Path
import random
from typing import Any


def _content_payload(
    dataset_name: str,
    num_graphs: int,
    seed: int,
    train_indices: tuple[int, ...],
    validation_indices: tuple[int, ...],
    test_indices: tuple[int, ...],
    dataset_manifest_hash: str,
) -> dict[str, Any]:
    return {
        "dataset_name": dataset_name,
        "num_graphs": num_graphs,
        "seed": seed,
        "train_indices": list(train_indices),
        "validation_indices": list(validation_indices),
        "test_indices": list(test_indices),
        "dataset_manifest_hash": dataset_manifest_hash,
    }


def _hash_payload(payload: dict[str, Any]) -> str:
    canonical = json.dumps(payload, sort_keys=True, separators=(",", ":"))
    return sha256(canonical.encode("utf-8")).hexdigest()


@dataclass(frozen=True)
class DatasetSplit:
    """A complete, immutable and content-addressed dataset split."""

    dataset_name: str
    num_graphs: int
    seed: int
    train_indices: tuple[int, ...]
    validation_indices: tuple[int, ...]
    test_indices: tuple[int, ...]
    split_hash: str
    dataset_manifest_hash: str = ""

    def __post_init__(self) -> None:
        if not self.dataset_name.strip():
            raise ValueError("dataset_name must not be empty")
        if not isinstance(self.num_graphs, int) or isinstance(self.num_graphs, bool):
            raise ValueError("num_graphs must be an integer")
        if self.num_graphs < 3:
            raise ValueError("num_graphs must be at least three")
        if self.dataset_manifest_hash and (
            len(self.dataset_manifest_hash) != 64
            or any(character not in "0123456789abcdef" for character in self.dataset_manifest_hash)
        ):
            raise ValueError("dataset manifest hash must be a lowercase SHA256")
        partitions = (
            self.train_indices,
            self.validation_indices,
            self.test_indices,
        )
        if any(not partition for partition in partitions):
            raise ValueError("every partition must contain at least one graph")
        flat = tuple(index for partition in partitions for index in partition)
        if any(
            not isinstance(index, int)
            or isinstance(index, bool)
            or not 0 <= index < self.num_graphs
            for index in flat
        ):
            raise ValueError("split indices must be valid graph indices")
        if len(flat) != self.num_graphs or set(flat) != set(range(self.num_graphs)):
            raise ValueError("split partitions must be disjoint and exhaustive")
        expected = _hash_payload(self.content_payload())
        if self.split_hash != expected:
            raise ValueError("split hash does not match split content")

    def content_payload(self) -> dict[str, Any]:
        """Return the canonical content covered by ``split_hash``."""

        return _content_payload(
            self.dataset_name,
            self.num_graphs,
            self.seed,
            self.train_indices,
            self.validation_indices,
            self.test_indices,
            self.dataset_manifest_hash,
        )

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-serializable representation including its hash."""

        payload = asdict(self)
        for key in ("train_indices", "validation_indices", "test_indices"):
            payload[key] = list(payload[key])
        return payload


def create_split(
    dataset_name: str,
    num_graphs: int,
    train_size: int,
    validation_size: int,
    test_size: int,
    seed: int,
    dataset_manifest_hash: str = "",
) -> DatasetSplit:
    """Create exact-sized partitions with an isolated deterministic RNG."""

    if not dataset_name.strip():
        raise ValueError("dataset_name must not be empty")
    sizes = (train_size, validation_size, test_size)
    if any(not isinstance(size, int) or isinstance(size, bool) or size < 1 for size in sizes):
        raise ValueError("partition sizes must be positive integers")
    if sum(sizes) != num_graphs:
        raise ValueError("partition sizes must sum exactly to num_graphs")
    indices = list(range(num_graphs))
    random.Random(seed).shuffle(indices)
    train_end = train_size
    validation_end = train_end + validation_size
    train = tuple(indices[:train_end])
    validation = tuple(indices[train_end:validation_end])
    test = tuple(indices[validation_end:])
    payload = _content_payload(
        dataset_name, num_graphs, seed, train, validation, test, dataset_manifest_hash
    )
    return DatasetSplit(
        dataset_name=dataset_name,
        num_graphs=num_graphs,
        seed=seed,
        train_indices=train,
        validation_indices=validation,
        test_indices=test,
        split_hash=_hash_payload(payload),
        dataset_manifest_hash=dataset_manifest_hash,
    )


def create_ratio_split(
    dataset_name: str,
    num_graphs: int,
    seed: int,
    dataset_manifest_hash: str,
    ratios: tuple[float, float, float] = (0.8, 0.1, 0.1),
) -> DatasetSplit:
    """Create a deterministic ratio split bound to a dataset manifest."""

    if (
        len(dataset_manifest_hash) != 64
        or any(character not in "0123456789abcdef" for character in dataset_manifest_hash)
    ):
        raise ValueError("dataset manifest hash must be a lowercase SHA256")
    if len(ratios) != 3 or any(ratio <= 0 for ratio in ratios):
        raise ValueError("split ratios must contain three positive values")
    if abs(sum(ratios) - 1.0) > 1e-9:
        raise ValueError("split ratios must sum to one")
    train_size = int(num_graphs * ratios[0])
    validation_size = int(num_graphs * ratios[1])
    test_size = num_graphs - train_size - validation_size
    if min(train_size, validation_size, test_size) < 1:
        raise ValueError("ratio split must produce nonempty partitions")
    return create_split(
        dataset_name,
        num_graphs,
        train_size,
        validation_size,
        test_size,
        seed,
        dataset_manifest_hash,
    )


def save_split(split: DatasetSplit, path: Path) -> None:
    """Persist a split as human-readable JSON."""

    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(
        json.dumps(split.to_dict(), indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )


def load_split(path: Path) -> DatasetSplit:
    """Load and validate a persisted split, rejecting altered content."""

    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    required = {
        "dataset_name",
        "num_graphs",
        "seed",
        "train_indices",
        "validation_indices",
        "test_indices",
        "split_hash",
        "dataset_manifest_hash",
    }
    if set(payload) != required:
        raise ValueError("split JSON has missing or unexpected fields")
    content = {key: payload[key] for key in required if key != "split_hash"}
    if payload["split_hash"] != _hash_payload(content):
        raise ValueError("split hash does not match persisted content")
    return DatasetSplit(
        dataset_name=payload["dataset_name"],
        num_graphs=payload["num_graphs"],
        seed=payload["seed"],
        train_indices=tuple(payload["train_indices"]),
        validation_indices=tuple(payload["validation_indices"]),
        test_indices=tuple(payload["test_indices"]),
        split_hash=payload["split_hash"],
        dataset_manifest_hash=payload["dataset_manifest_hash"],
    )
