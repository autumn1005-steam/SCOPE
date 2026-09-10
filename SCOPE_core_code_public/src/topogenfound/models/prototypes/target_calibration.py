"""Few-shot-only optimization of a standalone target dataset embedding."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
import math
from types import MappingProxyType

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from topogenfound.data.graph_batch import collate_graphs
from topogenfound.data.partitions import (
    EvaluationGraphView,
    PartitionAccessError,
    TrainGraphView,
    require_train_view,
)
from topogenfound.data.train_size_bound import TrainOnlySizeBound
from topogenfound.models.dataset_conditioning import DatasetConditionedGraphAEWrapper
from topogenfound.models.prototypes.records import (
    canonical_json_sha256,
    require_sha256,
    tensor_sha256,
)
from topogenfound.models.topology_losses import degree_loss, transitivity_loss
from topogenfound.selection.probe import TrainGraphProvider
from topogenfound.stage1_config import TargetCalibrationSettings


def canonical_target_latent_sha256(
    mu: Tensor,
    graph_ids: tuple[str, ...],
    target_indices: tuple[int, ...],
    target_fewshot_hash: str,
    target_name: str,
    stage1_checkpoint_sha256: str,
    source_split_hashes: Mapping[str, str],
) -> str:
    return canonical_json_sha256(
        {
            "mu_sha256": tensor_sha256(mu),
            "graph_ids": graph_ids,
            "target_indices": target_indices,
            "target_fewshot_hash": target_fewshot_hash,
            "target_name": target_name,
            "stage1_checkpoint_sha256": stage1_checkpoint_sha256,
            "source_split_hashes": dict(sorted(source_split_hashes.items())),
        }
    )


@dataclass(frozen=True, init=False)
class TargetLatentArtifact:
    _mu: Tensor
    graph_ids: tuple[str, ...]
    target_indices: tuple[int, ...]
    target_fewshot_hash: str
    target_name: str
    stage1_checkpoint_sha256: str
    source_split_hashes: Mapping[str, str]
    target_latent_sha256: str

    def __init__(
        self,
        mu: Tensor,
        graph_ids: tuple[str, ...],
        target_fewshot_hash: str,
        target_name: str,
        stage1_checkpoint_sha256: str,
        source_split_hashes: Mapping[str, str],
        target_indices: tuple[int, ...],
        target_latent_sha256: str | None = None,
    ) -> None:
        cloned = mu.detach().cpu().clone()
        hashes = MappingProxyType(dict(sorted(source_split_hashes.items())))
        digest = target_latent_sha256 or canonical_target_latent_sha256(
            cloned,
            tuple(graph_ids),
            tuple(target_indices),
            target_fewshot_hash,
            target_name,
            stage1_checkpoint_sha256,
            hashes,
        )
        object.__setattr__(self, "_mu", cloned)
        object.__setattr__(self, "graph_ids", tuple(graph_ids))
        object.__setattr__(self, "target_indices", tuple(target_indices))
        object.__setattr__(self, "target_fewshot_hash", target_fewshot_hash)
        object.__setattr__(self, "target_name", target_name)
        object.__setattr__(self, "stage1_checkpoint_sha256", stage1_checkpoint_sha256)
        object.__setattr__(self, "source_split_hashes", hashes)
        object.__setattr__(self, "target_latent_sha256", digest)
        self.validate_content()

    @property
    def mu(self) -> Tensor:
        return self._mu.clone()

    def validate_content(self) -> None:
        if self._mu.ndim != 2 or self._mu.shape[0] < 1:
            raise ValueError("target mu must have shape [N,D]")
        if not torch.is_floating_point(self._mu) or not torch.isfinite(self._mu).all():
            raise ValueError("target mu must contain finite floating-point values")
        if len(self.graph_ids) != len(self._mu) or len(set(self.graph_ids)) != len(self.graph_ids):
            raise ValueError("target graph IDs must map one-to-one to mu rows")
        if len(self.target_indices) != len(self.graph_ids) or len(set(self.target_indices)) != len(self.target_indices) or any(not isinstance(index, int) or isinstance(index, bool) or index < 0 for index in self.target_indices):
            raise ValueError("target indices must map one-to-one to graph IDs")
        if any(not isinstance(graph_id, str) or not graph_id.strip() for graph_id in self.graph_ids):
            raise ValueError("target graph IDs must be nonempty strings")
        if not self.target_fewshot_hash.strip() or not self.target_name.strip():
            raise ValueError("target identity name and few-shot hash must not be empty")
        require_sha256(self.stage1_checkpoint_sha256, "stage1_checkpoint_sha256")
        if not self.source_split_hashes or any(not name.strip() or not value.strip() for name, value in self.source_split_hashes.items()):
            raise ValueError("source split provenance must be nonempty")
        expected = canonical_target_latent_sha256(
            self._mu,
            self.graph_ids,
            self.target_indices,
            self.target_fewshot_hash,
            self.target_name,
            self.stage1_checkpoint_sha256,
            self.source_split_hashes,
        )
        if self.target_latent_sha256 != expected:
            raise ValueError("target latent SHA-256 differs from current content")

    def reordered(self, graph_ids: tuple[str, ...]) -> "TargetLatentArtifact":
        """Return rows in the requested exact graph-ID permutation."""

        requested = tuple(graph_ids)
        if len(requested) != len(self.graph_ids) or set(requested) != set(self.graph_ids):
            raise ValueError("requested graph IDs must be an exact permutation")
        rows = {graph_id: index for index, graph_id in enumerate(self.graph_ids)}
        indices = torch.tensor(
            [rows[graph_id] for graph_id in requested],
            dtype=torch.long,
            device=self.mu.device,
        )
        return TargetLatentArtifact(
            self._mu.index_select(0, indices),
            requested,
            self.target_fewshot_hash,
            self.target_name,
            self.stage1_checkpoint_sha256,
            self.source_split_hashes,
            tuple(self.target_indices[rows[graph_id]] for graph_id in requested),
        )


@dataclass(frozen=True, init=False)
class TargetCalibrationResult:
    _target_embedding: Tensor
    target_latents: TargetLatentArtifact
    loss_history: tuple[float, ...]
    initialization_weights: Mapping[str, float]

    def __init__(self, target_embedding, target_latents, loss_history, initialization_weights) -> None:
        object.__setattr__(self, "_target_embedding", target_embedding.detach().cpu().clone())
        object.__setattr__(self, "target_latents", target_latents)
        object.__setattr__(self, "loss_history", tuple(loss_history))
        object.__setattr__(self, "initialization_weights", MappingProxyType(dict(initialization_weights)))

    @property
    def target_embedding(self) -> Tensor:
        return self._target_embedding.clone()


def _normalize_source_weights(
    source_weights: Mapping[str, float], source_names: tuple[str, ...]
) -> tuple[Tensor, Mapping[str, float]]:
    if not isinstance(source_weights, Mapping) or set(source_weights) != set(source_names):
        raise ValueError("source weights must provide exactly every selected source")
    values: list[float] = []
    for source in source_names:
        value = source_weights[source]
        if (
            not isinstance(value, (int, float))
            or isinstance(value, bool)
            or not math.isfinite(float(value))
            or float(value) < 0.0
        ):
            raise ValueError("source weights must be finite and nonnegative")
        values.append(float(value))
    scale = max(values)
    if scale <= 0.0:
        raise ValueError("source weights must have a positive total")
    scaled = [value / scale for value in values]
    total = math.fsum(scaled)
    normalized = [value / total for value in scaled]
    mapping = MappingProxyType(dict(zip(source_names, normalized)))
    return torch.tensor(normalized, dtype=torch.float64), mapping


class TargetEmbeddingCalibrator:
    """Optimize only a new target embedding from target few-shot train graphs."""

    def __init__(
        self,
        provider: TrainGraphProvider,
        config: TargetCalibrationSettings,
        size_bound: TrainOnlySizeBound,
        *,
        stage1_checkpoint_sha256: str,
        seed: int = 0,
    ) -> None:
        if not isinstance(config, TargetCalibrationSettings):
            raise TypeError("config must be TargetCalibrationSettings")
        if not isinstance(size_bound, TrainOnlySizeBound):
            raise TypeError("size_bound must be TrainOnlySizeBound")
        if not isinstance(seed, int) or isinstance(seed, bool) or seed < 0:
            raise ValueError("seed must be a nonnegative integer")
        require_sha256(stage1_checkpoint_sha256, "stage1_checkpoint_sha256")
        if (
            not isinstance(config.optimizer_steps, int)
            or isinstance(config.optimizer_steps, bool)
            or config.optimizer_steps < 1
        ):
            raise ValueError("optimizer_steps must be a positive integer")
        numeric = (
            config.learning_rate,
            config.degree_weight,
            config.clustering_weight,
        )
        if any(not math.isfinite(float(value)) for value in numeric):
            raise ValueError("target calibration weights and rate must be finite")
        if config.learning_rate <= 0 or config.degree_weight < 0 or config.clustering_weight < 0:
            raise ValueError("target calibration rate must be positive and weights nonnegative")
        if config.source_embedding_initialization != "weighted_source_mean":
            raise ValueError("unsupported target embedding initialization")
        self.provider = provider
        self.config = config
        self.size_bound = size_bound
        self.stage1_checkpoint_sha256 = stage1_checkpoint_sha256
        self.seed = seed

    def fit(
        self,
        model: DatasetConditionedGraphAEWrapper,
        target_view: TrainGraphView | EvaluationGraphView,
        *,
        source_weights: Mapping[str, float],
    ) -> TargetCalibrationResult:
        if not isinstance(model, DatasetConditionedGraphAEWrapper):
            raise TypeError("model must be a DatasetConditionedGraphAEWrapper")
        target = require_train_view(target_view)
        if target.role != "fewshot_train":
            raise PartitionAccessError(
                f"target calibration requires fewshot_train, received {target.role!r}"
            )
        if target.split_hash != self.size_bound.target_fewshot_hash:
            raise ValueError("target few-shot view differs from frozen size bound")
        source_names = tuple(model.embedding_table.index.source_names)
        if set(self.size_bound.source_split_hashes) != set(source_names):
            raise ValueError("size bound selected sources differ from embedding table")
        model_checkpoint = getattr(model, "_stage1_checkpoint_sha256", None)
        model_splits = getattr(model, "_stage1_source_split_hashes", None)
        if model_checkpoint != self.stage1_checkpoint_sha256:
            raise ValueError("target calibration Stage-I checkpoint differs from model")
        if model_splits is None or dict(model_splits) != dict(self.size_bound.source_split_hashes):
            raise ValueError("target calibration source split hashes differ from Stage-I model")
        if target.dataset_name in source_names:
            raise ValueError("target dataset must not be a selected source")
        normalized_tensor, normalized_mapping = _normalize_source_weights(
            source_weights, source_names
        )

        identity_resolver = getattr(self.provider, "get_graph_ids", None)
        if not callable(identity_resolver):
            raise TypeError("target calibration provider must expose an identity manifest")
        expected_graph_ids = tuple(identity_resolver(target))
        raw_records = tuple(self.provider.get_graphs(target))
        if len(raw_records) != len(target.indices) or len(expected_graph_ids) != len(target.indices) or not raw_records:
            raise ValueError("provider target graph count differs from few-shot view")
        if tuple(record.graph_id for record in raw_records) != expected_graph_ids:
            raise ValueError("provider target graph identities differ from identity manifest")
        ordered = sorted(
            zip(expected_graph_ids, target.indices, raw_records), key=lambda item: item[0]
        )
        records = tuple(item[2] for item in ordered)
        if any(record.dataset_id != target.dataset_name for record in records):
            raise ValueError("provider record identity differs from target view")
        graph_ids = tuple(item[0] for item in ordered)
        target_indices = tuple(item[1] for item in ordered)
        if len(set(graph_ids)) != len(graph_ids):
            raise ValueError("target graph IDs must be unique")
        self.size_bound.validate_records(records)

        source_matrix = model.embedding_table.embedding.weight.detach()
        device = source_matrix.device
        batch = collate_graphs(records, max_nodes=self.size_bound.max_nodes).to(device)
        weights = normalized_tensor.to(device=device, dtype=source_matrix.dtype)
        target_embedding = nn.Parameter((weights @ source_matrix).detach().clone())
        for parameter in model.parameters():
            parameter.requires_grad_(False)
            parameter.grad = None
        optimizer = torch.optim.AdamW(
            [target_embedding], lr=self.config.learning_rate
        )
        generator = torch.Generator(device=device).manual_seed(self.seed)
        was_training = model.training
        model.eval()
        losses: list[float] = []
        try:
            for _ in range(self.config.optimizer_steps):
                expanded = target_embedding.unsqueeze(0).expand(len(batch.graph_id), -1)
                mu, logvar = model.graph_ae.encode(batch, dataset_embedding=expanded)
                latent = model.graph_ae.reparameterize(mu, logvar, generator=generator)
                logits = model.graph_ae.decode(
                    latent, batch, dataset_embedding=expanded
                )
                reconstruction = F.binary_cross_entropy_with_logits(
                    logits.masked_select(batch.edge_mask),
                    batch.adjacency.masked_select(batch.edge_mask),
                )
                probabilities = torch.sigmoid(logits).masked_fill(~batch.edge_mask, 0.0)
                loss = reconstruction
                if self.config.degree_weight:
                    loss = loss + self.config.degree_weight * degree_loss(
                        probabilities, batch.adjacency, batch
                    )
                if self.config.clustering_weight:
                    loss = loss + self.config.clustering_weight * transitivity_loss(
                        probabilities, batch.adjacency, batch
                    )
                if not torch.isfinite(loss):
                    raise ValueError("target calibration produced a nonfinite loss")
                loss.backward()
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)
                losses.append(float(loss.detach().cpu().item()))
            with torch.no_grad():
                expanded = target_embedding.unsqueeze(0).expand(len(batch.graph_id), -1)
                target_mu, _ = model.graph_ae.encode(
                    batch, dataset_embedding=expanded
                )
        finally:
            model.train(was_training)
            for parameter in model.parameters():
                parameter.grad = None
        return TargetCalibrationResult(
            target_embedding.detach().cpu().clone(),
            TargetLatentArtifact(
                target_mu.detach().cpu().clone(),
                graph_ids,
                target.split_hash,
                target.dataset_name,
                self.stage1_checkpoint_sha256,
                self.size_bound.source_split_hashes,
                target_indices,
            ),
            tuple(losses),
            normalized_mapping,
        )


__all__ = [
    "TargetCalibrationResult",
    "TargetEmbeddingCalibrator",
    "TargetLatentArtifact",
    "canonical_target_latent_sha256",
]
