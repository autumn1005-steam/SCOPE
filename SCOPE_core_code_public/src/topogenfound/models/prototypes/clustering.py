"""Deterministic tangent-space K-means with stable labels."""

from __future__ import annotations

from dataclasses import dataclass
import math
import warnings

import torch
from torch import Tensor


@dataclass(frozen=True)
class TangentKMeansResult:
    assignments: Tensor
    centers: Tensor
    cluster_sizes: Tensor
    inertia: float
    iterations: int
    backend: str
    n_init: int
    max_iter: int


def _repair_empty(x: Tensor, assignments: Tensor, centers: Tensor) -> tuple[Tensor, Tensor]:
    assignments = assignments.clone()
    sizes = torch.bincount(assignments, minlength=len(centers))
    for empty in torch.nonzero(sizes == 0, as_tuple=False).flatten().tolist():
        assigned_distance = (x - centers[assignments]).square().sum(dim=1)
        candidates = torch.nonzero(sizes[assignments] > 1, as_tuple=False).flatten()
        if len(candidates) == 0:
            raise RuntimeError("unable to repair empty cluster")
        values = assigned_distance[candidates]
        farthest = candidates[torch.argmax(values)].item()
        donor = assignments[farthest].item()
        assignments[farthest] = empty
        sizes[donor] -= 1
        sizes[empty] += 1
    centers = torch.stack([x[assignments == index].mean(dim=0) for index in range(len(centers))])
    return assignments, centers


def _stable(
    assignments: Tensor, centers: Tensor
) -> tuple[Tensor, Tensor, Tensor]:
    order = sorted(range(len(centers)), key=lambda index: tuple(centers[index].tolist()))
    ordered = torch.tensor(order, dtype=torch.long, device=centers.device)
    inverse = torch.empty_like(ordered)
    inverse[ordered] = torch.arange(len(order), device=centers.device)
    relabeled = inverse[assignments]
    return relabeled, centers[ordered], torch.bincount(relabeled, minlength=len(order))


def _torch_kmeans(
    x: Tensor, k: int, seed: int, n_init: int, max_iter: int
) -> tuple[Tensor, Tensor, float, int]:
    cpu = x.detach().to(device="cpu", dtype=torch.float64)
    generator = torch.Generator(device="cpu").manual_seed(seed)
    best: tuple[float, tuple[tuple[float, ...], ...], Tensor, Tensor, int] | None = None
    for _ in range(n_init):
        centers = cpu[torch.randperm(len(cpu), generator=generator)[:k]].clone()
        assignments = torch.zeros(len(cpu), dtype=torch.long)
        iterations = 0
        for iterations in range(1, max_iter + 1):
            proposed = torch.cdist(cpu, centers).argmin(dim=1)
            proposed, new_centers = _repair_empty(cpu, proposed, centers)
            if torch.equal(proposed, assignments) and torch.equal(new_centers, centers):
                centers = new_centers
                break
            assignments, centers = proposed, new_centers
        assignments, centers = _repair_empty(cpu, assignments, centers)
        inertia = float((cpu - centers[assignments]).square().sum().item())
        key = tuple(tuple(row) for row in centers.tolist())
        candidate = (inertia, key, assignments.clone(), centers.clone(), iterations)
        if best is None or candidate[:2] < best[:2]:
            best = candidate
    assert best is not None
    return best[2], best[3], best[0], best[4]


def deterministic_tangent_kmeans(
    latents: Tensor,
    *,
    num_clusters: int,
    backend: str,
    seed: int,
    n_init: int = 10,
    max_iter: int = 100,
) -> TangentKMeansResult:
    """Cluster finite tangent rows without empty clusters or backend label drift."""

    if not isinstance(latents, Tensor) or latents.ndim != 2 or latents.shape[1] < 1:
        raise ValueError("latents must have shape [N,D]")
    if not torch.is_floating_point(latents) or not torch.isfinite(latents).all():
        raise ValueError("latents must be finite floating-point values")
    for value, label in ((num_clusters, "num_clusters"), (n_init, "n_init"), (max_iter, "max_iter")):
        if not isinstance(value, int) or isinstance(value, bool) or value < 1:
            raise ValueError(f"{label} must be a positive integer")
    if latents.shape[0] < num_clusters:
        raise ValueError("N must be at least K")
    if backend not in {"sklearn", "torch"}:
        raise ValueError("backend must be 'sklearn' or 'torch'")
    if not isinstance(seed, int) or isinstance(seed, bool) or seed < 0:
        raise ValueError("seed must be a nonnegative integer")

    if backend == "sklearn":
        from sklearn.cluster import KMeans
        from sklearn.exceptions import ConvergenceWarning

        with warnings.catch_warnings():
            warnings.simplefilter("ignore", ConvergenceWarning)
            estimator = KMeans(
                n_clusters=num_clusters,
                random_state=seed,
                n_init=n_init,
                max_iter=max_iter,
                algorithm="lloyd",
            ).fit(latents.detach().cpu().to(torch.float64).numpy())
        cpu = latents.detach().cpu().to(torch.float64)
        assignments = torch.tensor(estimator.labels_, dtype=torch.long)
        centers = torch.tensor(estimator.cluster_centers_, dtype=torch.float64)
        assignments, centers = _repair_empty(cpu, assignments, centers)
        inertia = float((cpu - centers[assignments]).square().sum().item())
        iterations = int(estimator.n_iter_)
    else:
        assignments, centers, inertia, iterations = _torch_kmeans(
            latents, num_clusters, seed, n_init, max_iter
        )
    assignments, centers, sizes = _stable(assignments, centers)
    if (sizes == 0).any() or not math.isfinite(inertia):
        raise RuntimeError("K-means produced an invalid cluster result")
    return TangentKMeansResult(
        assignments.to(latents.device),
        centers.to(device=latents.device, dtype=latents.dtype),
        sizes.to(latents.device),
        inertia,
        iterations,
        backend,
        n_init,
        max_iter,
    )


__all__ = ["TangentKMeansResult", "deterministic_tangent_kmeans"]
