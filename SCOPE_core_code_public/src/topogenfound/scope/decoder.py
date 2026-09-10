from __future__ import annotations

from dataclasses import dataclass, field
import math

import torch
from torch import Tensor, nn

from .control import StructuralControl, build_feasible_degree_budget
from .local_closure import (
    DistributionalLocalClosureBatch,
    LocalClosureBatch,
    degree_strata,
    supported_degree_strata,
)
from .hard_projection import (
    FeasibleHardProjection,
    HardProjectionConfig,
    HardProjectionResult,
)
from .projection import ProjectionConfig, ProjectionResult, SymmetricDegreeProjection


@dataclass(frozen=True)
class SCOPEConfig:
    plan_dim: int = 21
    residual_dim: int = 8
    max_nodes: int = 186
    node_noise_dim: int = 16
    context_dim: int = 48
    node_hidden_dim: int = 32
    pair_hidden_dim: int = 64
    strict_threshold: float = 0.5
    projection: ProjectionConfig = field(default_factory=ProjectionConfig)
    hard_projection: HardProjectionConfig = field(default_factory=HardProjectionConfig)
    projection_input_gauge: str = "none"
    projection_input_max_abs: float | None = None
    projection_input_conditioning: str = "uniform_graph_scale"

    def __post_init__(self) -> None:
        dimensions = (
            self.plan_dim,
            self.residual_dim,
            self.max_nodes,
            self.node_noise_dim,
            self.context_dim,
            self.node_hidden_dim,
            self.pair_hidden_dim,
        )
        if any(value < 1 for value in dimensions):
            raise ValueError("all SCOPE dimensions must be positive")
        if self.plan_dim != 21 or self.residual_dim != 8:
            raise ValueError("SCOPE requires the frozen 21D plan and 8D residual")
        if self.max_nodes > 186:
            raise ValueError("max_nodes exceeds the frozen model support")
        if self.strict_threshold != 0.5:
            raise ValueError("strict_threshold is frozen at 0.5")
        if self.projection_input_gauge not in {
            "none",
            "node_additive_zero_row",
        }:
            raise ValueError("unsupported projection input gauge")
        if self.projection_input_max_abs is not None and (
            not math.isfinite(self.projection_input_max_abs)
            or self.projection_input_max_abs <= 0.0
        ):
            raise ValueError("projection input max abs must be positive and finite")
        if self.projection_input_conditioning not in {
            "uniform_graph_scale",
            "elementwise_clamp",
        }:
            raise ValueError("unsupported projection input conditioning")


@dataclass(frozen=True)
class SCOPEOutput:
    raw_logits: Tensor
    projected_logits: Tensor
    probabilities: Tensor
    hard_adjacency: Tensor
    straight_through_adjacency: Tensor
    node_mask: Tensor
    target_degrees: Tensor
    budget_shape_retention: Tensor
    budget_fractional_graphical_slack: Tensor
    budget_reference_edge_margin: Tensor
    projection: ProjectionResult
    hard_projection: HardProjectionResult
    local_closure_target: Tensor | None = None
    local_closure_active_mask: Tensor | None = None
    distributional_closure_target: Tensor | None = None
    distributional_closure_active_mask: Tensor | None = None


def active_pair_mask(node_mask: Tensor) -> Tensor:
    if node_mask.ndim != 2 or node_mask.dtype is not torch.bool:
        raise ValueError("node_mask must be boolean with shape [B,N]")
    pair_mask = node_mask[:, :, None] & node_mask[:, None, :]
    diagonal = torch.eye(node_mask.shape[1], dtype=torch.bool, device=node_mask.device)
    return pair_mask & ~diagonal[None]


def _canonicalize_node_additive_projection_gauge(
    raw_logits: Tensor,
    node_mask: Tensor,
) -> Tensor:
    """Remove the node-additive logit component invisible to degree projection."""
    pair_mask = active_pair_mask(node_mask)
    weights = pair_mask.to(dtype=raw_logits.dtype)
    counts = node_mask.sum(dim=1).to(dtype=raw_logits.dtype)
    row_sums = (raw_logits * weights).sum(dim=-1)
    total = row_sums.sum(dim=-1, keepdim=True)

    graph_potential_sum = total / (2.0 * (counts - 1.0)[:, None])
    general = (
        row_sums - graph_potential_sum
    ) / (counts - 2.0).clamp_min(1.0)[:, None]
    two_node = 0.5 * row_sums
    potentials = torch.where(
        (counts > 2.0)[:, None],
        general,
        two_node,
    ) * node_mask.to(dtype=raw_logits.dtype)
    canonical = (
        raw_logits
        - potentials[:, :, None]
        - potentials[:, None, :]
    ) * weights
    return 0.5 * (canonical + canonical.transpose(1, 2))


def _condition_projection_input_contrast(
    raw_logits: Tensor,
    node_mask: Tensor,
    max_abs: float | None,
    *,
    conditioning: str = "uniform_graph_scale",
) -> Tensor:
    """Bound identifiable contrast per graph without changing its geometry."""
    if max_abs is None:
        return raw_logits
    pair_mask = active_pair_mask(node_mask)
    weights = pair_mask.to(dtype=raw_logits.dtype)
    if conditioning == "elementwise_clamp":
        return raw_logits.clamp(min=-max_abs, max=max_abs) * weights
    if conditioning != "uniform_graph_scale":
        raise ValueError("unsupported projection input conditioning")
    active_abs_max = (raw_logits.abs() * weights).amax(
        dim=(1, 2),
        keepdim=True,
    )
    scale = (active_abs_max / max_abs).clamp_min(1.0).detach()
    return (raw_logits / scale) * weights


def target_transitivity_from_plan(plan: Tensor) -> Tensor:
    if plan.ndim != 2 or plan.shape[1] != 21:
        raise ValueError("plan must have shape [B,21]")
    eps = 1e-4
    density = plan[:, 1].clamp(eps, 1.0 - eps)
    return torch.sigmoid(torch.logit(density) + plan[:, 12]).clamp(0.0, 1.0)


class ExchangeableRoleEncoder(nn.Module):
    def __init__(self, config: SCOPEConfig) -> None:
        super().__init__()
        self.config = config
        self.residual_context = nn.Sequential(
            nn.Linear(config.residual_dim, config.context_dim),
            nn.Tanh(),
        )
        self.noise_projection = nn.Linear(config.node_noise_dim, config.node_hidden_dim)
        self.context_projection = nn.Linear(config.context_dim, config.node_hidden_dim)
        self.node_update = nn.Sequential(nn.Tanh(), nn.Linear(config.node_hidden_dim, config.node_hidden_dim), nn.Tanh())
        self.role_head = nn.Linear(config.node_hidden_dim, 1)

    def forward(
        self, residual: Tensor, node_counts: Tensor, node_noise: Tensor
    ) -> tuple[Tensor, Tensor]:
        nodes = node_noise.shape[1]
        node_mask = torch.arange(nodes, device=node_noise.device)[None, :] < node_counts[:, None]
        context = self.residual_context(residual)
        hidden = self.noise_projection(node_noise) + self.context_projection(context)[:, None, :]
        hidden = self.node_update(hidden)
        roles = self.role_head(hidden).squeeze(-1)
        weights = node_mask.to(dtype=hidden.dtype)
        roles = roles * weights
        features = torch.cat((hidden, roles[:, :, None]), dim=-1) * weights[:, :, None]
        return roles, features


class ExchangeablePairAffinity(nn.Module):
    def __init__(self, config: SCOPEConfig) -> None:
        super().__init__()
        feature_dim = config.node_hidden_dim + 1
        pair_dim = 3 * feature_dim + config.residual_dim
        self.network = nn.Sequential(
            nn.Linear(pair_dim, config.pair_hidden_dim),
            nn.SiLU(),
            nn.Linear(config.pair_hidden_dim, config.pair_hidden_dim),
            nn.SiLU(),
            nn.Linear(config.pair_hidden_dim, 1),
        )

    def forward(
        self,
        node_features: Tensor,
        residual: Tensor,
        node_mask: Tensor,
    ) -> Tensor:
        left = node_features[:, :, None, :]
        right = node_features[:, None, :, :]
        batch, nodes = node_features.shape[:2]
        residual_pairs = residual[:, None, None, :].expand(batch, nodes, nodes, -1)
        pair_features = torch.cat(
            (left + right, (left - right).abs(), left * right, residual_pairs), dim=-1
        )
        logits = self.network(pair_features).squeeze(-1)
        logits = 0.5 * (logits + logits.transpose(1, 2))
        return logits * active_pair_mask(node_mask).to(dtype=logits.dtype)


class SCOPEDecoder(nn.Module):
    def __init__(self, config: SCOPEConfig | None = None) -> None:
        super().__init__()
        self.config = config or SCOPEConfig()
        self.role_encoder = ExchangeableRoleEncoder(self.config)
        self.pair_affinity = ExchangeablePairAffinity(self.config)
        self.projection = SymmetricDegreeProjection(self.config.projection)
        self.hard_projection = FeasibleHardProjection(self.config.hard_projection)

    def _validate(
        self, plan: Tensor, residual: Tensor, node_counts: Tensor, node_noise: Tensor
    ) -> None:
        if plan.ndim != 2 or plan.shape[1] != self.config.plan_dim:
            raise ValueError("plan must have shape [B,21]")
        if residual.ndim != 2 or residual.shape[1] != self.config.residual_dim:
            raise ValueError("residual must have shape [B,8]")
        if node_counts.ndim != 1 or node_counts.dtype not in (torch.int32, torch.int64):
            raise ValueError("node_counts must be an integer tensor with shape [B]")
        if node_noise.ndim != 3 or node_noise.shape[2] != self.config.node_noise_dim:
            raise ValueError("node_noise has an invalid shape")
        batch = plan.shape[0]
        if residual.shape[0] != batch or node_counts.shape[0] != batch or node_noise.shape[0] != batch:
            raise ValueError("all SCOPE inputs must share a batch dimension")
        if node_noise.shape[1] > self.config.max_nodes:
            raise ValueError("node_noise exceeds max_nodes")
        if (node_counts < 2).any() or (node_counts > node_noise.shape[1]).any():
            raise ValueError("node_counts are outside the supplied node support")
        if not plan.is_floating_point() or not residual.is_floating_point() or not node_noise.is_floating_point():
            raise ValueError("plan, residual, and node_noise must be floating point")
        if plan.dtype != residual.dtype or plan.dtype != node_noise.dtype:
            raise ValueError("floating SCOPE inputs must share a dtype")
        if plan.device != residual.device or plan.device != node_noise.device or plan.device != node_counts.device:
            raise ValueError("all SCOPE inputs must share a device")
        if not torch.isfinite(plan).all() or not torch.isfinite(residual).all() or not torch.isfinite(node_noise).all():
            raise ValueError("SCOPE inputs must be finite")

    def _budgets(
        self, plan: Tensor, roles: Tensor, node_counts: Tensor, nodes: int
    ) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor]:
        target_degrees: list[Tensor] = []
        masks: list[Tensor] = []
        shape_retention: list[Tensor] = []
        fractional_slack: list[Tensor] = []
        reference_edge_margin: list[Tensor] = []
        for row in range(plan.shape[0]):
            count = int(node_counts[row].item())
            control = StructuralControl.from_plan(plan[row], node_count=count)
            budget = build_feasible_degree_budget(control, roles[row, :count])
            target_degrees.append(
                torch.nn.functional.pad(budget.target_degrees, (0, nodes - count))
            )
            masks.append(torch.arange(nodes, device=plan.device) < count)
            shape_retention.append(budget.shape_retention)
            fractional_slack.append(budget.min_fractional_graphical_slack)
            reference_edge_margin.append(budget.min_reference_edge_margin)
        return (
            torch.stack(target_degrees),
            torch.stack(masks),
            torch.stack(shape_retention),
            torch.stack(fractional_slack),
            torch.stack(reference_edge_margin),
        )

    def _local_closure_pair_bias(
        self,
        target_degrees: Tensor,
        node_mask: Tensor,
        local_closure: LocalClosureBatch,
    ) -> Tensor:
        """Permutation-invariant non-additive affinity modulation for DCLR.

        Same-stratum pair interactions survive the degree projection unlike a
        pure node-wise additive bias, while centering removes the graph-wide
        density direction.
        """
        batch, nodes = target_degrees.shape
        bias = target_degrees.new_zeros((batch, nodes, nodes))
        pair_mask = active_pair_mask(node_mask)
        for row in range(batch):
            count = int(node_mask[row].sum().item())
            bucket_ids, _ = degree_strata(target_degrees[row, :count].detach())
            valid = bucket_ids >= 0
            if bool(valid.any()):
                valid_indices = torch.nonzero(valid, as_tuple=False).flatten()
                valid[valid_indices] &= local_closure.active_mask[row, bucket_ids[valid_indices]]
            node_signal = target_degrees.new_zeros((count,))
            if bool(valid.any()):
                node_signal[valid] = local_closure.residuals[row, bucket_ids[valid]]
            same = (bucket_ids[:, None] == bucket_ids[None, :]) & valid[:, None] & valid[None, :]
            local = 0.5 * (node_signal[:, None] + node_signal[None, :]) * same.to(target_degrees.dtype)
            active = pair_mask[row, :count, :count]
            if bool(active.any()):
                local = local - local[active].mean()
            bias[row, :count, :count] = local * active.to(local.dtype)
        return bias

    def _distributional_closure_pair_bias(
        self,
        target_degrees: Tensor,
        node_mask: Tensor,
        roles: Tensor,
        distributional_closure: DistributionalLocalClosureBatch,
    ) -> Tensor:
        batch, nodes = target_degrees.shape
        bias = target_degrees.new_zeros((batch, nodes, nodes))
        pair_mask = active_pair_mask(node_mask)
        centers = target_degrees.new_tensor([0.0, 0.025, 0.125, 0.275, 0.425, 0.60, 0.80, 0.95])
        for row in range(batch):
            count = int(node_mask[row].sum().item())
            bucket_ids, _ = degree_strata(target_degrees[row, :count].detach())
            active = pair_mask[row, :count, :count]
            local = target_degrees.new_zeros((count, count))
            for bucket in range(4):
                if not bool(distributional_closure.active_mask[row, bucket]):
                    continue
                members = bucket_ids == bucket
                if int(members.sum().item()) < 2:
                    continue
                target = distributional_closure.target_histogram[row, bucket]
                mean = torch.sum(target * centers)
                variance = torch.sum(target * (centers - mean).square())
                spread = torch.sqrt(variance.clamp_min(torch.finfo(target.dtype).eps))
                tail = target[-2:].sum() - target[:3].sum()
                same = members[:, None] & members[None, :] & active
                if not bool(same.any()):
                    continue
                role_gap = torch.abs(roles[row, :count, None] - roles[row, None, :count])
                role_pair = roles[row, :count, None] * roles[row, None, :count]
                gap_centered = role_gap - role_gap[same].mean()
                pair_centered = role_pair - role_pair[same].mean()
                bucket_bias = (
                    torch.logit(mean.clamp(1e-4, 1.0 - 1e-4))
                    + spread * gap_centered
                    + 0.5 * tail * pair_centered
                )
                local = local + bucket_bias * same.to(local.dtype)
            if bool(active.any()):
                local = local - local[active].mean()
            bias[row, :count, :count] = local * active.to(local.dtype)
        return bias

    def forward(
        self,
        plan: Tensor,
        residual: Tensor,
        node_counts: Tensor,
        node_noise: Tensor,
        local_closure: LocalClosureBatch | None = None,
        distributional_closure: DistributionalLocalClosureBatch | None = None,
        *,
        apply_local_closure_redistribution: bool = True,
    ) -> SCOPEOutput:
        self._validate(plan, residual, node_counts, node_noise)
        roles, node_features = self.role_encoder(residual, node_counts, node_noise)
        (
            target_degrees,
            node_mask,
            budget_shape_retention,
            budget_fractional_graphical_slack,
            budget_reference_edge_margin,
        ) = self._budgets(
            plan, roles, node_counts, node_noise.shape[1]
        )
        raw_logits = self.pair_affinity(node_features, residual, node_mask)
        if local_closure is not None:
            raw_logits = raw_logits + self._local_closure_pair_bias(
                target_degrees, node_mask, local_closure
            )
        if distributional_closure is not None:
            if (
                distributional_closure.target_histogram.shape != (plan.shape[0], 4, 8)
                or distributional_closure.active_mask.shape != (plan.shape[0], 4)
            ):
                raise ValueError("distributional_closure must have shape [B,4,8]")
            if (
                distributional_closure.target_histogram.device != plan.device
                or distributional_closure.active_mask.device != plan.device
                or distributional_closure.target_histogram.dtype != plan.dtype
            ):
                raise ValueError("distributional_closure must share decoder dtype/device")
            raw_logits = raw_logits + self._distributional_closure_pair_bias(
                target_degrees, node_mask, roles, distributional_closure
            )
        if self.config.projection_input_gauge == "node_additive_zero_row":
            raw_logits = _canonicalize_node_additive_projection_gauge(
                raw_logits,
                node_mask,
            )
        raw_logits = _condition_projection_input_contrast(
            raw_logits,
            node_mask,
            self.config.projection_input_max_abs,
            conditioning=self.config.projection_input_conditioning,
        )
        projection = self.projection(raw_logits, target_degrees, node_mask)
        pair_mask = active_pair_mask(node_mask)
        if local_closure is not None:
            if (
                local_closure.residuals.shape != (plan.shape[0], 4)
                or local_closure.active_mask.shape != (plan.shape[0], 4)
                or local_closure.target_clustering.shape != (plan.shape[0], 4)
            ):
                raise ValueError("local_closure must have shape [B,4]")
            if (
                local_closure.residuals.device != plan.device
                or local_closure.target_clustering.device != plan.device
                or local_closure.active_mask.device != plan.device
                or local_closure.residuals.dtype != plan.dtype
                or local_closure.target_clustering.dtype != plan.dtype
            ):
                raise ValueError("local_closure must share decoder dtype/device")
        effective_local_mask = None
        if local_closure is not None:
            effective_local_mask = (
                local_closure.active_mask & supported_degree_strata(target_degrees, node_mask)
            )
        effective_distributional_mask = None
        if distributional_closure is not None:
            effective_distributional_mask = (
                distributional_closure.active_mask
                & supported_degree_strata(target_degrees, node_mask)
            )
        hard_projection = self.hard_projection(
            projection.probabilities,
            target_degrees,
            node_mask,
            target_transitivity=target_transitivity_from_plan(plan),
            target_local_clustering=(
                None if local_closure is None else local_closure.target_clustering
            ),
            local_closure_active_mask=effective_local_mask,
            target_distributional_local_clustering=(
                None if distributional_closure is None else distributional_closure.target_histogram
            ),
            distributional_local_closure_active_mask=effective_distributional_mask,
            apply_local_closure_redistribution=apply_local_closure_redistribution,
        )
        hard_adjacency = hard_projection.adjacency & pair_mask
        hard_float = hard_adjacency.to(dtype=projection.probabilities.dtype)
        straight_through = (
            hard_float.detach()
            - projection.probabilities.detach()
            + projection.probabilities
        ) * pair_mask.to(dtype=projection.probabilities.dtype)
        return SCOPEOutput(
            raw_logits=raw_logits,
            projected_logits=projection.projected_logits,
            probabilities=projection.probabilities,
            hard_adjacency=hard_adjacency,
            straight_through_adjacency=straight_through,
            node_mask=node_mask,
            target_degrees=target_degrees,
            budget_shape_retention=budget_shape_retention,
            budget_fractional_graphical_slack=budget_fractional_graphical_slack,
            budget_reference_edge_margin=budget_reference_edge_margin,
            projection=projection,
            hard_projection=hard_projection,
            local_closure_target=(
                None if local_closure is None else local_closure.target_clustering
            ),
            local_closure_active_mask=effective_local_mask,
            distributional_closure_target=(
                None if distributional_closure is None else distributional_closure.target_histogram
            ),
            distributional_closure_active_mask=effective_distributional_mask,
        )
