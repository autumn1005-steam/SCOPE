"""Target-only residual encoder and exchangeable topology-plan decoder."""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import Tensor, nn

from topogenfound.data.graph_batch import GraphBatch
from topogenfound.models.decoders.exchangeable import (
    ExchangeableDecoderConfig,
    ExchangeableTopologyDecoder,
)
from topogenfound.models.encoders import MaskedGraphEncoder


class TargetResidualEncoder(nn.Module):
    """Encode target few-shot graphs into a diagonal residual posterior."""

    def __init__(self, *, input_dim: int, hidden_dim: int, residual_dim: int) -> None:
        super().__init__()
        self.residual_dim = residual_dim
        self.encoder = MaskedGraphEncoder(
            input_dim=input_dim,
            hidden_dim=hidden_dim,
            latent_dim=residual_dim,
        )

    def forward(self, batch: GraphBatch) -> tuple[Tensor, Tensor]:
        return self.encoder(batch)


@dataclass(frozen=True)
class TargetResidualPrior:
    """Aggregate target-only diagonal Gaussian used by every Gate C config."""

    mean: Tensor
    logvar: Tensor

    def __post_init__(self) -> None:
        if self.mean.ndim != 1 or self.logvar.shape != self.mean.shape:
            raise ValueError("residual prior tensors must have equal shape [R]")
        if not torch.isfinite(self.mean).all() or not torch.isfinite(self.logvar).all():
            raise ValueError("residual prior tensors must be finite")

    @classmethod
    def from_posteriors(cls, mu: Tensor, logvar: Tensor) -> "TargetResidualPrior":
        if mu.ndim != 2 or logvar.shape != mu.shape or mu.shape[0] < 1:
            raise ValueError("posterior tensors must have equal shape [B,R]")
        if not torch.isfinite(mu).all() or not torch.isfinite(logvar).all():
            raise ValueError("posterior tensors must be finite")
        mean = mu.mean(dim=0)
        second_moment = (torch.exp(logvar) + mu.square()).mean(dim=0)
        variance = (second_moment - mean.square()).clamp_min(1e-8)
        return cls(mean=mean.detach(), logvar=torch.log(variance).detach())

    def sample(self, count: int, *, generator: torch.Generator) -> Tensor:
        if isinstance(count, bool) or not isinstance(count, int) or count < 1:
            raise ValueError("count must be a positive integer")
        noise = torch.randn(
            (count, self.mean.numel()),
            dtype=self.mean.dtype,
            device=self.mean.device,
            generator=generator,
        )
        return self.mean.unsqueeze(0) + torch.exp(0.5 * self.logvar).unsqueeze(0) * noise


@dataclass(frozen=True)
class PlanResidualDecoderConfig:
    plan_dim: int
    residual_dim: int
    max_nodes: int
    node_noise_dim: int = 16
    context_dim: int = 48
    node_hidden_dim: int = 32
    pair_hidden_dim: int = 64

    def __post_init__(self) -> None:
        for name in (
            "plan_dim",
            "residual_dim",
            "max_nodes",
            "node_noise_dim",
            "context_dim",
            "node_hidden_dim",
            "pair_hidden_dim",
        ):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int) or value < 1:
                raise ValueError(f"{name} must be a positive integer")
        if self.max_nodes < 2:
            raise ValueError("max_nodes must be at least two")


@dataclass(frozen=True)
class PlanResidualOutput:
    logits: Tensor
    probabilities: Tensor
    node_mask: Tensor


class ExchangeablePlanResidualDecoder(nn.Module):
    """Decode explicit plans and target residuals without persistent node IDs."""

    def __init__(self, config: PlanResidualDecoderConfig) -> None:
        super().__init__()
        self.config = config
        self.decoder = ExchangeableTopologyDecoder(
            ExchangeableDecoderConfig(
                latent_dim=config.plan_dim + config.residual_dim,
                max_nodes=config.max_nodes,
                node_noise_dim=config.node_noise_dim,
                context_dim=config.context_dim,
                node_hidden_dim=config.node_hidden_dim,
                pair_hidden_dim=config.pair_hidden_dim,
            )
        )

    def forward(
        self,
        plan: Tensor,
        residual: Tensor,
        node_counts: Tensor,
        node_noise: Tensor,
    ) -> PlanResidualOutput:
        cfg = self.config
        if plan.ndim != 2 or plan.shape[1] != cfg.plan_dim:
            raise ValueError("plan must have shape [B,plan_dim]")
        if residual.ndim != 2 or residual.shape[1] != cfg.residual_dim:
            raise ValueError("residual must have shape [B,residual_dim]")
        if plan.shape[0] != residual.shape[0]:
            raise ValueError("plan and residual batch sizes must match")
        if not torch.isfinite(plan).all() or not torch.isfinite(residual).all():
            raise ValueError("plan and residual must be finite")
        batch_size = plan.shape[0]
        if node_counts.shape != (batch_size,):
            raise ValueError("node_counts must have shape [B]")
        if node_noise.shape != (
            batch_size,
            cfg.max_nodes,
            cfg.node_noise_dim,
        ):
            raise ValueError("node_noise shape mismatch")

        plan = plan
        residual = residual.to(device=plan.device, dtype=plan.dtype)
        counts = node_counts.to(device=plan.device, dtype=torch.long)
        node_mask = (
            torch.arange(cfg.max_nodes, device=plan.device).unsqueeze(0)
            < counts.unsqueeze(1)
        )
        latent = torch.cat((plan, residual), dim=-1)
        logits = self.decoder(latent, counts, node_mask, node_noise)
        pair_mask = node_mask.unsqueeze(1) & node_mask.unsqueeze(2)
        diagonal = torch.eye(
            cfg.max_nodes, dtype=torch.bool, device=plan.device
        ).unsqueeze(0)
        edge_mask = pair_mask & ~diagonal
        probabilities = torch.sigmoid(logits).masked_fill(~edge_mask, 0.0)
        return PlanResidualOutput(
            logits=logits,
            probabilities=probabilities,
            node_mask=node_mask,
        )
