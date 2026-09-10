"""Fixed-budget, target-train-only trainer for the V4 plan-residual generator."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from hashlib import sha256
import json
import math
from pathlib import Path
from typing import Sequence

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from topogenfound.data.graph_batch import GraphRecord, collate_graphs
from topogenfound.models.plan_residual_generator import (
    ExchangeablePlanResidualDecoder,
    TargetResidualEncoder,
)
from topogenfound.training.plan_consistency import (
    PLAN_LOSS_KEYS,
    plan_consistency_loss,
)
from topogenfound.training.stage1_checkpoint import (
    Stage1CheckpointPaths,
    load_stage1_checkpoint,
    save_stage1_checkpoint,
)


@dataclass(frozen=True)
class PlanResidualTrainerConfig:
    target_dataset: str
    optimizer_steps: int
    batch_size: int
    learning_rate: float
    seed: int
    max_nodes: int
    bce_weight: float
    kl_weight: float
    density_weight: float
    degree_weight: float
    clustering_weight: float
    spectrum_weight: float

    def __post_init__(self) -> None:
        if not isinstance(self.target_dataset, str) or not self.target_dataset.strip():
            raise ValueError("target_dataset must not be empty")
        for name in ("optimizer_steps", "batch_size", "max_nodes"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int) or value < 1:
                raise ValueError(f"{name} must be a positive integer")
        if isinstance(self.seed, bool) or not isinstance(self.seed, int):
            raise ValueError("seed must be an integer")
        for name in (
            "learning_rate",
            "bce_weight",
            "kl_weight",
            "density_weight",
            "degree_weight",
            "clustering_weight",
            "spectrum_weight",
        ):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                raise ValueError(f"{name} must be numeric")
            numeric = float(value)
            if not math.isfinite(numeric) or numeric < 0:
                raise ValueError(f"{name} must be finite and nonnegative")
        if self.learning_rate <= 0:
            raise ValueError("learning_rate must be positive")
        if self.max_nodes < 2:
            raise ValueError("max_nodes must be at least two")


@dataclass(frozen=True)
class PlanResidualTrainingResult:
    optimizer_step: int
    loss_history: tuple[dict[str, float], ...]
    training_dataset_ids: tuple[str, ...]
    config_hash: str
    evidence_hash: str
    validation_access_count: int = 0
    test_access_count: int = 0
    source_access_count: int = 0


def _canonical_hash(payload: object) -> str:
    encoded = json.dumps(
        payload,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    ).encode("utf-8")
    return sha256(encoded).hexdigest()


def plan_residual_config_hash(config: PlanResidualTrainerConfig) -> str:
    if not isinstance(config, PlanResidualTrainerConfig):
        raise TypeError("config must be PlanResidualTrainerConfig")
    return _canonical_hash(asdict(config))


def build_plan_residual_checkpoint_paths(root: Path) -> Stage1CheckpointPaths:
    root = Path(root)
    return Stage1CheckpointPaths(
        tensor_path=root / "plan_residual_checkpoint.pt",
        metadata_path=root / "plan_residual_checkpoint.json",
    )


def _evidence_hash(records: Sequence[GraphRecord], plans: Tensor) -> str:
    digest = sha256()
    for record in records:
        digest.update(record.dataset_id.encode("utf-8"))
        digest.update(b"\0")
        digest.update(record.graph_id.encode("utf-8"))
        digest.update(b"\0")
        for tensor in (record.adjacency, record.node_features):
            value = tensor.detach().cpu().contiguous()
            digest.update(str(value.dtype).encode("ascii"))
            digest.update(str(tuple(value.shape)).encode("ascii"))
            digest.update(value.numpy().tobytes())
    value = plans.detach().cpu().contiguous()
    digest.update(str(value.dtype).encode("ascii"))
    digest.update(str(tuple(value.shape)).encode("ascii"))
    digest.update(value.numpy().tobytes())
    return digest.hexdigest()


def _validate_evidence(
    records: Sequence[GraphRecord],
    plans: Tensor,
    config: PlanResidualTrainerConfig,
) -> None:
    if not records:
        raise ValueError("target few-shot train records must not be empty")
    if any(record.dataset_id != config.target_dataset for record in records):
        raise ValueError("only target few-shot train records are authorized")
    graph_ids = [record.graph_id for record in records]
    if len(set(graph_ids)) != len(graph_ids):
        raise ValueError("target few-shot train graph IDs must be unique")
    for record in records:
        record.validate()
        if record.num_nodes < 2 or record.num_nodes > config.max_nodes:
            raise ValueError("target few-shot train graph exceeds model support")
    if plans.shape != (len(records), 21):
        raise ValueError("plans must have shape [record_count,21]")
    if not plans.is_floating_point() or not torch.isfinite(plans).all():
        raise ValueError("plans must be finite floating tensors")


def _load_resume(
    *,
    paths: Stage1CheckpointPaths,
    module: nn.ModuleDict,
    optimizer: torch.optim.Optimizer,
    config_hash: str,
    evidence_hash: str,
    batch_generator: torch.Generator,
    residual_generator: torch.Generator,
    node_generator: torch.Generator,
    device: torch.device,
) -> tuple[int, list[dict[str, float]]]:
    state, metadata = load_stage1_checkpoint(paths, map_location=device)
    if metadata.get("config_hash") != config_hash:
        raise ValueError("resume config hash mismatch")
    if metadata.get("evidence_hash") != evidence_hash:
        raise ValueError("resume evidence hash mismatch")
    expected = {
        "model_state",
        "optimizer_state",
        "batch_generator_state",
        "residual_generator_state",
        "node_generator_state",
        "optimizer_step",
        "loss_history",
    }
    if set(state) != expected:
        raise ValueError("resume checkpoint schema mismatch")
    module.load_state_dict(state["model_state"], strict=True)
    optimizer.load_state_dict(state["optimizer_state"])
    batch_generator.set_state(state["batch_generator_state"].cpu())
    residual_generator.set_state(state["residual_generator_state"].cpu())
    node_generator.set_state(state["node_generator_state"].cpu())
    step = state["optimizer_step"]
    history = state["loss_history"]
    if isinstance(step, bool) or not isinstance(step, int) or step < 0:
        raise ValueError("invalid checkpoint optimizer step")
    if not isinstance(history, list) or len(history) != step:
        raise ValueError("invalid checkpoint loss history")
    return step, [dict(row) for row in history]


def _save(
    *,
    paths: Stage1CheckpointPaths,
    module: nn.ModuleDict,
    optimizer: torch.optim.Optimizer,
    config_hash: str,
    evidence_hash: str,
    target_dataset: str,
    step: int,
    history: list[dict[str, float]],
    batch_generator: torch.Generator,
    residual_generator: torch.Generator,
    node_generator: torch.Generator,
) -> None:
    save_stage1_checkpoint(
        paths,
        tensor_state={
            "model_state": module.state_dict(),
            "optimizer_state": optimizer.state_dict(),
            "batch_generator_state": batch_generator.get_state(),
            "residual_generator_state": residual_generator.get_state(),
            "node_generator_state": node_generator.get_state(),
            "optimizer_step": step,
            "loss_history": history,
        },
        metadata={
            "artifact_type": "v4_plan_residual_training_checkpoint",
            "config_hash": config_hash,
            "evidence_hash": evidence_hash,
            "optimizer_step": step,
            "target_dataset": target_dataset,
            "validation_access_count": 0,
            "test_access_count": 0,
            "source_access_count": 0,
        },
    )


def train_plan_residual(
    *,
    encoder: TargetResidualEncoder,
    decoder: ExchangeablePlanResidualDecoder,
    records: Sequence[GraphRecord],
    plans: Tensor,
    config: PlanResidualTrainerConfig,
    checkpoint_paths: Stage1CheckpointPaths,
    resume: bool = False,
    stop_after_steps: int | None = None,
    device: str | torch.device = "cpu",
) -> PlanResidualTrainingResult:
    """Train to an exact optimizer-step budget using target train evidence only."""

    _validate_evidence(records, plans, config)
    if decoder.config.max_nodes != config.max_nodes:
        raise ValueError("decoder max_nodes differs from trainer config")
    if encoder.residual_dim != decoder.config.residual_dim:
        raise ValueError("encoder and decoder residual dimensions differ")
    if stop_after_steps is None:
        terminal_step = config.optimizer_steps
    elif (
        isinstance(stop_after_steps, bool)
        or not isinstance(stop_after_steps, int)
        or stop_after_steps < 1
        or stop_after_steps > config.optimizer_steps
    ):
        raise ValueError("stop_after_steps must lie within the fixed budget")
    else:
        terminal_step = stop_after_steps

    device_value = torch.device(device)
    module = nn.ModuleDict({"encoder": encoder, "decoder": decoder}).to(device_value)
    optimizer = torch.optim.Adam(module.parameters(), lr=config.learning_rate)
    batch_generator = torch.Generator(device="cpu").manual_seed(config.seed + 101)
    residual_generator = torch.Generator(device="cpu").manual_seed(config.seed + 211)
    node_generator = torch.Generator(device="cpu").manual_seed(config.seed + 307)
    cfg_hash = plan_residual_config_hash(config)
    evidence_hash = _evidence_hash(records, plans)
    step = 0
    history: list[dict[str, float]] = []
    if resume:
        step, history = _load_resume(
            paths=checkpoint_paths,
            module=module,
            optimizer=optimizer,
            config_hash=cfg_hash,
            evidence_hash=evidence_hash,
            batch_generator=batch_generator,
            residual_generator=residual_generator,
            node_generator=node_generator,
            device=device_value,
        )
    if step > terminal_step:
        raise ValueError("checkpoint has passed requested terminal step")

    plan_values = plans.detach().to(device=device_value, dtype=torch.float32)
    plan_weights = {
        "density": config.density_weight,
        "degree_shape": config.degree_weight,
        "clustering_shape": config.clustering_weight,
        "spectrum": config.spectrum_weight,
    }
    if tuple(plan_weights) != PLAN_LOSS_KEYS:
        raise AssertionError("plan loss key order drifted")

    module.train()
    while step < terminal_step:
        take = min(config.batch_size, len(records))
        indices = torch.randperm(len(records), generator=batch_generator)[:take]
        selected = [records[int(index)] for index in indices]
        batch = collate_graphs(selected, max_nodes=config.max_nodes).to(device_value)
        batch_plans = plan_values[indices.to(device_value)]
        mu, logvar = encoder(batch)
        residual_noise = torch.randn(
            mu.shape,
            dtype=mu.dtype,
            generator=residual_generator,
        ).to(device_value)
        residual = mu + torch.exp(0.5 * logvar) * residual_noise
        node_noise = torch.randn(
            (take, config.max_nodes, decoder.config.node_noise_dim),
            dtype=mu.dtype,
            generator=node_generator,
        ).to(device_value)
        output = decoder(batch_plans, residual, batch.num_nodes, node_noise)
        edge_mask = batch.edge_mask
        bce = F.binary_cross_entropy_with_logits(
            output.logits[edge_mask], batch.adjacency[edge_mask]
        )
        kl = -0.5 * torch.mean(1.0 + logvar - mu.square() - torch.exp(logvar))
        plan_loss = plan_consistency_loss(
            output.probabilities,
            output.node_mask,
            batch_plans,
            plan_weights,
        )
        total = (
            config.bce_weight * bce
            + config.kl_weight * kl
            + plan_loss.total
        )
        if not torch.isfinite(total):
            raise FloatingPointError("plan-residual training loss is nonfinite")
        optimizer.zero_grad(set_to_none=True)
        total.backward()
        optimizer.step()
        step += 1
        history.append(
            {
                "step": float(step),
                "total": float(total.detach().cpu()),
                "bce": float(bce.detach().cpu()),
                "kl": float(kl.detach().cpu()),
                "plan": float(plan_loss.total.detach().cpu()),
            }
        )

    _save(
        paths=checkpoint_paths,
        module=module,
        optimizer=optimizer,
        config_hash=cfg_hash,
        evidence_hash=evidence_hash,
        target_dataset=config.target_dataset,
        step=step,
        history=history,
        batch_generator=batch_generator,
        residual_generator=residual_generator,
        node_generator=node_generator,
    )
    return PlanResidualTrainingResult(
        optimizer_step=step,
        loss_history=tuple(history),
        training_dataset_ids=(config.target_dataset,),
        config_hash=cfg_hash,
        evidence_hash=evidence_hash,
    )


__all__ = [
    "PlanResidualTrainerConfig",
    "PlanResidualTrainingResult",
    "build_plan_residual_checkpoint_paths",
    "plan_residual_config_hash",
    "train_plan_residual",
]
