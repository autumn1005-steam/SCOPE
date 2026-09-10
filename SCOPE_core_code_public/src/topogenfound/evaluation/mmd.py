"""Versioned Gaussian-EMD MMD used by TopoGenFound generation evaluation."""

from __future__ import annotations

import math
from typing import Sequence

import numpy as np


MMD_IMPLEMENTATION_VERSION = "topshd-gaussian-emd-v1"


def _normalized(histogram: np.ndarray, width: int) -> np.ndarray:
    result = np.zeros(width, dtype=np.float64)
    values = np.asarray(histogram, dtype=np.float64).reshape(-1)
    result[: min(width, len(values))] = values[:width]
    total = result.sum()
    return result / total if total > 0 else result


def gaussian_emd_mmd(
    reference: Sequence[np.ndarray],
    generated: Sequence[np.ndarray],
    *,
    width: int,
    sigma: float,
    distance_scaling: float,
) -> float:
    """Return nonnegative MMD from normalized 1-D histogram EMD distances."""

    if len(reference) < 2 or len(generated) < 2 or width < 1 or sigma <= 0 or distance_scaling <= 0:
        raise ValueError("MMD requires two nonempty sets and positive constants")
    left = np.stack([_normalized(item, width) for item in reference])
    right = np.stack([_normalized(item, width) for item in generated])

    def kernel(first: np.ndarray, second: np.ndarray) -> np.ndarray:
        distances = np.abs(np.cumsum(first[:, None, :], axis=-1) - np.cumsum(second[None, :, :], axis=-1)).sum(axis=-1)
        distances /= distance_scaling
        return np.exp(-(distances * distances) / (2.0 * sigma * sigma))

    xx, yy, xy = kernel(left, left), kernel(right, right), kernel(left, right)
    n, m = len(left), len(right)
    mmd2 = (xx.sum() - np.trace(xx)) / (n * (n - 1)) + (yy.sum() - np.trace(yy)) / (m * (m - 1)) - 2.0 * xy.mean()
    if not math.isfinite(float(mmd2)):
        raise ValueError("MMD is non-finite")
    return math.sqrt(max(float(mmd2), 0.0))
