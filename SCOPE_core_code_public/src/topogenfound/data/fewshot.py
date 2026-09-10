"""Reproducible few-shot subsets drawn exclusively from target training data.

Source project: TEMPOFOUND target-training-only selection protocol.
Source path: audited few-shot adaptation concept in docs/ARCHITECTURE_DESIGN.md.
Source snapshot: 1ABD250C4AD75E10B6990390FCC7E49452BC31FABF1226DEBF338481DF2A45B6.
Reuse status: reimplemented for static graph collections.
Modifications: immutable training capability output, ceil-based sample counts,
two-graph minimum, and isolated sampling RNG.
"""

from __future__ import annotations

import math
import random
from hashlib import sha256
import json
from pathlib import Path

from topogenfound.data.partitions import TrainGraphView
from topogenfound.data.splits import DatasetSplit


def create_fewshot_view(
    split: DatasetSplit, ratio: float, seed: int
) -> TrainGraphView:
    """Sample a deterministic subset of the formal training partition only."""

    if not 0.0 < ratio <= 1.0:
        raise ValueError("few-shot ratio must be in (0, 1]")
    train_indices = split.train_indices
    if len(train_indices) < 2:
        raise ValueError("few-shot training requires at least two training graphs")
    sample_size = max(2, math.ceil(len(train_indices) * ratio))
    sample_size = min(sample_size, len(train_indices))
    selected = set(random.Random(seed).sample(train_indices, sample_size))
    ordered = tuple(index for index in train_indices if index in selected)
    return TrainGraphView(
        dataset_name=split.dataset_name,
        split_hash=split.split_hash,
        indices=ordered,
        role="fewshot_train",
    )


def save_fewshot_view(
    view: TrainGraphView, ratio: float, seed: int, path: Path
) -> None:
    """Persist a canonical few-shot view and its content hash."""

    if view.role != "fewshot_train":
        raise ValueError("only a fewshot_train view can be persisted here")
    if not 0.0 < ratio <= 1.0:
        raise ValueError("few-shot ratio must be in (0, 1]")
    payload = {
        "dataset_name": view.dataset_name,
        "parent_split_hash": view.split_hash,
        "indices": list(view.indices),
        "role": view.role,
        "ratio": ratio,
        "seed": seed,
    }
    canonical = json.dumps(payload, sort_keys=True, separators=(",", ":"))
    payload["fewshot_hash"] = sha256(canonical.encode("utf-8")).hexdigest()
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(
        json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
