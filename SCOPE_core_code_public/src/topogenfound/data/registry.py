"""Lazy registry for the six Phase A TU graph datasets.

Source project: TopSHD.
Source path: audited TU-loading concepts documented in docs/CODEBASE_MAPPING.md.
Source snapshot: 465AF893F78BCFBFF0374A79F53D09DD2EF58612BF666AA9E40A2D60763DFB58.
Reuse status: wrapped/reimplemented.
Modifications: explicit six-dataset allowlist, normalized names, and lazy PyG
import so registry inspection never triggers a download.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any


class DatasetRegistry:
    """Allowlisted access to supported TU datasets."""

    _NAMES = (
        "MUTAG",
        "PROTEINS",
        "IMDB-BINARY",
        "ENZYMES",
        "DD",
        "COLLAB",
    )

    @classmethod
    def names(cls) -> tuple[str, ...]:
        """Return canonical dataset names in experiment order."""

        return cls._NAMES

    @staticmethod
    def _normalize(name: str) -> str:
        return name.strip().upper().replace("_", "-").replace(" ", "-")

    @staticmethod
    def _load_tu(root: Path, name: str) -> Any:
        from torch_geometric.datasets import TUDataset

        return TUDataset(root=str(root / name), name=name)

    @classmethod
    def load(cls, name: str, root: Path) -> Any:
        """Load a supported dataset, importing PyG only after validation."""

        normalized = cls._normalize(name)
        if normalized not in cls._NAMES:
            raise KeyError(
                f"unknown dataset {name!r}; supported datasets: {', '.join(cls._NAMES)}"
            )
        return cls._load_tu(Path(root), normalized)

