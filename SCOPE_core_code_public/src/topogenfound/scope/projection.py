from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import Tensor, nn


@dataclass(frozen=True)
class ProjectionConfig:
    iterations: int = 32
    max_iterations: int = 256
    check_interval: int = 8
    damping: float = 0.5
    tolerance: float = 1e-3
    max_dual_step: float = 5.0
    epsilon: float = 1e-6
    continuation_min_step: float = 1.0 / 1024.0
    continuation_max_attempts: int = 256
    continuation_max_rejections_without_progress: int = 256
    continuation_min_iterations: int = 8

    def __post_init__(self) -> None:
        if self.iterations < 1:
            raise ValueError("iterations must be positive")
        if self.max_iterations < self.iterations:
            raise ValueError("max_iterations must be >= iterations")
        if self.check_interval < 1:
            raise ValueError("check_interval must be positive")
        if not 0.0 < self.damping <= 1.0:
            raise ValueError("damping must be in (0, 1]")
        if self.tolerance <= 0.0:
            raise ValueError("tolerance must be positive")
        if self.max_dual_step <= 0.0:
            raise ValueError("max_dual_step must be positive")
        if self.epsilon <= 0.0:
            raise ValueError("epsilon must be positive")
        if not 0.0 < self.continuation_min_step <= 1.0:
            raise ValueError("continuation_min_step must be in (0,1]")
        if self.continuation_max_attempts < 1:
            raise ValueError("continuation_max_attempts must be positive")
        if self.continuation_max_rejections_without_progress < 1:
            raise ValueError(
                "continuation_max_rejections_without_progress must be positive"
            )
        if self.continuation_min_iterations < 1:
            raise ValueError("continuation_min_iterations must be positive")


@dataclass(frozen=True)
class ProjectionResult:
    projected_logits: Tensor
    probabilities: Tensor
    node_duals: Tensor
    graph_duals: Tensor
    max_degree_residual: Tensor
    iterations: int
    converged: Tensor
    used_continuation: Tensor | None = None
    continuation_stages: Tensor | None = None
    used_full_hessian_warm_start: Tensor | None = None
    full_hessian_warm_start_steps: Tensor | None = None


class ProjectionConvergenceError(RuntimeError):
    def __init__(self, max_degree_residual: Tensor, tolerance: float) -> None:
        residual = max_degree_residual.detach().cpu().tolist()
        super().__init__(
            f"symmetric degree projection did not converge: residual={residual}, "
            f"tolerance={tolerance}"
        )
        self.max_degree_residual = max_degree_residual.detach()
        self.tolerance = tolerance




def _compose_symmetric_projected_logits(
    raw_logits: Tensor,
    node_duals: Tensor,
    graph_duals: Tensor,
) -> Tensor:
    """Compose projected logits without order-dependent symmetry drift.

    Building ``raw + alpha_i + alpha_j`` left-to-right can round (i,j) and
    (j,i) differently in float32 when the duals are large.  We first form
    symmetric pair terms, then close the matrix under transpose.  This does
    not change the mathematical projection problem; it only makes the
    structural symmetry invariant explicit in floating-point arithmetic.
    """
    symmetric_raw = 0.5 * (raw_logits + raw_logits.transpose(1, 2))
    pair_duals = node_duals[:, :, None] + node_duals[:, None, :]
    projected = symmetric_raw + pair_duals + graph_duals[:, None, :]
    return 0.5 * (projected + projected.transpose(1, 2))

def _masked_symmetric_sigmoid(logits: Tensor, node_mask: Tensor) -> tuple[Tensor, Tensor]:
    pair_mask = node_mask[:, :, None] & node_mask[:, None, :]
    diagonal = torch.eye(logits.shape[-1], dtype=torch.bool, device=logits.device)
    pair_mask = pair_mask & ~diagonal[None]
    probabilities = torch.sigmoid(logits) * pair_mask.to(dtype=logits.dtype)
    return probabilities, pair_mask


@dataclass(frozen=True)
class _ProjectionState:
    projected_logits: Tensor
    probabilities: Tensor
    pair_mask: Tensor
    node_duals: Tensor
    graph_duals: Tensor
    max_degree_residual: Tensor
    converged: Tensor
    iterations: int


class SymmetricDegreeProjection(nn.Module):
    def __init__(self, config: ProjectionConfig | None = None) -> None:
        super().__init__()
        self.config = config or ProjectionConfig()

    def _validate(self, raw_logits: Tensor, target_degrees: Tensor, node_mask: Tensor) -> None:
        if raw_logits.ndim != 3 or raw_logits.shape[1] != raw_logits.shape[2]:
            raise ValueError("raw_logits must have shape [B,N,N]")
        expected = raw_logits.shape[:2]
        if target_degrees.shape != expected:
            raise ValueError("target_degrees must have shape [B,N]")
        if node_mask.shape != expected or node_mask.dtype is not torch.bool:
            raise ValueError("node_mask must be boolean with shape [B,N]")
        if not raw_logits.is_floating_point() or not target_degrees.is_floating_point():
            raise ValueError("raw_logits and target_degrees must be floating point")
        if raw_logits.device != target_degrees.device or raw_logits.device != node_mask.device:
            raise ValueError("all projection inputs must share a device")
        if raw_logits.dtype != target_degrees.dtype:
            raise ValueError("raw_logits and target_degrees must share a dtype")
        if not torch.isfinite(raw_logits).all() or not torch.isfinite(target_degrees).all():
            raise ValueError("projection inputs must be finite")
        if not torch.allclose(raw_logits, raw_logits.transpose(1, 2), atol=1e-7, rtol=1e-7):
            raise ValueError("raw_logits must be symmetric")

        active = node_mask.sum(dim=1)
        if (active < 2).any():
            raise ValueError("each graph must contain at least two active nodes")
        maximum = (active - 1).to(dtype=target_degrees.dtype)[:, None]
        masked_degrees = torch.where(node_mask, target_degrees, torch.zeros_like(target_degrees))
        if not torch.equal(masked_degrees, target_degrees):
            raise ValueError("padded target degrees must be zero")
        if (target_degrees < 0.0).any() or (target_degrees > maximum).any():
            raise ValueError("target degrees are outside the feasible box")
        total = target_degrees.sum(dim=1)
        maximum_total = active.to(total.dtype) * (active - 1).to(total.dtype)
        if (total > maximum_total + self.config.tolerance).any():
            raise ValueError("target degree sum is infeasible")

    def _solve_stage(
        self,
        raw_logits: Tensor,
        target_degrees: Tensor,
        node_mask: Tensor,
        *,
        node_duals: Tensor | None = None,
        graph_duals: Tensor | None = None,
        minimum_iterations: int | None = None,
    ) -> _ProjectionState:
        active_weights = node_mask.to(dtype=raw_logits.dtype)
        active_counts = active_weights.sum(dim=1, keepdim=True)
        node_duals = (
            raw_logits.new_zeros(target_degrees.shape)
            if node_duals is None
            else node_duals
        )
        graph_duals = (
            raw_logits.new_zeros((raw_logits.shape[0], 1))
            if graph_duals is None
            else graph_duals
        )
        minimum = self.config.iterations if minimum_iterations is None else minimum_iterations

        projected_logits: Tensor | None = None
        probabilities: Tensor | None = None
        pair_mask: Tensor | None = None
        max_degree_residual: Tensor | None = None
        converged: Tensor | None = None
        iterations_used = 0

        for step in range(self.config.max_iterations):
            projected_logits = _compose_symmetric_projected_logits(
                raw_logits, node_duals, graph_duals
            )
            probabilities, _ = _masked_symmetric_sigmoid(projected_logits, node_mask)
            residual = (target_degrees - probabilities.sum(dim=-1)) * active_weights
            variance = (
                (probabilities * (1.0 - probabilities)).sum(dim=-1)
                .clamp_min(self.config.epsilon)
            )
            update = self.config.damping * residual / variance * active_weights
            update = update.clamp(
                min=-self.config.max_dual_step,
                max=self.config.max_dual_step,
            )
            node_duals = node_duals + update

            # Fix the additive gauge without changing any active-pair logit.
            mean_dual = (node_duals * active_weights).sum(dim=1, keepdim=True) / active_counts
            node_duals = (node_duals - mean_dual) * active_weights
            graph_duals = graph_duals + 2.0 * mean_dual
            iterations_used = step + 1

            should_check = (
                iterations_used >= minimum
                and (
                    iterations_used == minimum
                    or (iterations_used - minimum) % self.config.check_interval == 0
                    or iterations_used == self.config.max_iterations
                )
            )
            if not should_check:
                continue

            projected_logits = _compose_symmetric_projected_logits(
                raw_logits, node_duals, graph_duals
            )
            probabilities, pair_mask = _masked_symmetric_sigmoid(projected_logits, node_mask)
            residual_abs = (target_degrees - probabilities.sum(dim=-1)).abs() * active_weights
            max_degree_residual = residual_abs.max(dim=1).values
            converged = max_degree_residual <= self.config.tolerance
            if bool(converged.all()):
                break

        if projected_logits is None or probabilities is None or pair_mask is None:
            raise RuntimeError("projection loop did not produce a state")
        if max_degree_residual is None or converged is None:
            raise RuntimeError("projection loop did not evaluate convergence")
        projected_logits = torch.where(
            pair_mask, projected_logits, torch.zeros_like(projected_logits)
        )
        return _ProjectionState(
            projected_logits=projected_logits,
            probabilities=probabilities,
            pair_mask=pair_mask,
            node_duals=node_duals,
            graph_duals=graph_duals,
            max_degree_residual=max_degree_residual,
            converged=converged,
            iterations=iterations_used,
        )

    def _continuation_predict_duals_single(
        self,
        raw_logits: Tensor,
        node_mask: Tensor,
        state: _ProjectionState,
        delta_lambda: float,
    ) -> tuple[Tensor, Tensor]:
        """Predict the dual optimum at the next continuation parameter.

        Let beta_i = alpha_i + gamma / 2, so each active pair logit is

            lambda * raw_ij + beta_i + beta_j.

        At a feasible continuation state, implicit differentiation of the
        degree constraints gives

            H d(beta)/d(lambda) = -b,

        where

            H_ii = sum_j w_ij,
            H_ij = w_ij,
            b_i  = sum_j w_ij * raw_ij,
            w_ij = p_ij * (1 - p_ij).

        The predictor is numerical warm-start logic only.  It is detached
        from autograd; the accepted state is still produced by the ordinary
        differentiable _solve_stage corrector at the requested lambda.
        """
        if delta_lambda <= 0.0:
            return (
                state.node_duals.detach(),
                state.graph_duals.detach(),
            )

        if raw_logits.shape[0] != 1:
            raise ValueError(
                "continuation predictor expects a single graph"
            )

        with torch.no_grad():
            original_dtype = raw_logits.dtype

            active_index = torch.nonzero(
                node_mask[0],
                as_tuple=False,
            ).flatten()

            count = int(active_index.numel())

            if count < 2:
                return (
                    state.node_duals.detach(),
                    state.graph_duals.detach(),
                )

            raw = 0.5 * (
                raw_logits
                + raw_logits.transpose(1, 2)
            )

            local_raw = (
                raw[0][active_index][:, active_index]
                .to(dtype=torch.float64)
            )

            local_probabilities = (
                state.probabilities[0][active_index][:, active_index]
                .detach()
                .to(dtype=torch.float64)
            )

            weights = (
                local_probabilities
                * (1.0 - local_probabilities)
            )

            weights.fill_diagonal_(0.0)

            # Jacobian of degree constraints with respect to beta.
            hessian = (
                torch.diag(weights.sum(dim=-1))
                + weights
            )

            identity = torch.eye(
                count,
                dtype=torch.float64,
                device=raw_logits.device,
            )

            regularization = max(
                1e-10,
                1e-12
                * float(
                    hessian.diagonal()
                    .max()
                    .clamp_min(1.0)
                ),
            )

            hessian = (
                hessian
                + regularization * identity
            )

            forcing = (
                weights * local_raw
            ).sum(dim=-1)

            try:
                tangent = torch.linalg.solve(
                    hessian,
                    -forcing,
                )
            except RuntimeError:
                tangent = torch.linalg.lstsq(
                    hessian,
                    -forcing.unsqueeze(-1),
                ).solution.squeeze(-1)

            alpha = (
                state.node_duals
                .detach()
                .to(dtype=torch.float64)
                .clone()
            )

            gamma = (
                state.graph_duals
                .detach()
                .to(dtype=torch.float64)
                .clone()
            )

            # beta removes the alpha/gamma additive gauge.
            beta = (
                alpha[0, active_index]
                + 0.5 * gamma[0, 0]
            )

            predicted_beta = (
                beta
                + float(delta_lambda) * tangent
            )

            # Restore the same centered-alpha gauge used by _solve_stage.
            mean_beta = predicted_beta.mean()

            predicted_alpha = alpha.clone()
            predicted_alpha.zero_()

            predicted_alpha[0, active_index] = (
                predicted_beta - mean_beta
            )

            predicted_gamma = gamma.clone()
            predicted_gamma[0, 0] = (
                2.0 * mean_beta
            )

            return (
                predicted_alpha.to(dtype=original_dtype),
                predicted_gamma.to(dtype=original_dtype),
            )


    def _continuation_solve_single(
        self,
        raw_logits: Tensor,
        target_degrees: Tensor,
        node_mask: Tensor,
    ) -> tuple[_ProjectionState, int, int]:
        """Scale-aware predictor-corrector continuation to true logits.

        The scientific projection problem is unchanged.  The path starts at
        lambda=0 and an accepted result must reach lambda=1 under the original
        degree tolerance.

        v2.4.4 uses an implicit-function dual predictor before each ordinary
        _solve_stage corrector.  Rejected proposals reduce the lambda step;
        accepted proposals increase it.  The scale-aware minimum step remains
        a fail-closed numerical safeguard.
        """
        state = self._solve_stage(
            torch.zeros_like(raw_logits),
            target_degrees,
            node_mask,
            minimum_iterations=min(
                self.config.continuation_min_iterations,
                self.config.max_iterations,
            ),
        )

        if not bool(state.converged.all()):
            return state, 0, 0

        active_pairs = (
            node_mask.unsqueeze(2)
            & node_mask.unsqueeze(1)
        )

        diagonal = torch.eye(
            raw_logits.shape[-1],
            dtype=torch.bool,
            device=raw_logits.device,
        ).unsqueeze(0)

        active_pairs = active_pairs & ~diagonal

        affinity_scale = float(
            raw_logits.detach()
            .abs()
            .masked_fill(~active_pairs, 0.0)
            .amax()
            .cpu()
        )

        affinity_scale = max(
            1.0,
            affinity_scale,
        )

        effective_min_step = (
            self.config.continuation_min_step
            / affinity_scale
        )

        progress = 0.0
        step_size = 1.0
        accepted_stages = 0
        terminal_rescue_steps = 0

        # Keep the historical continuation_max_attempts contract:
        # it is the total candidate-proposal budget.
        total_attempts = 0

        # v2.4.4 adds a separate fail-closed stagnation watchdog.
        rejected_since_progress = 0

        while progress < 1.0:
            if (
                total_attempts
                >= self.config.continuation_max_attempts
            ):
                return state, accepted_stages, terminal_rescue_steps

            if (
                rejected_since_progress
                >= self.config.continuation_max_rejections_without_progress
            ):
                return state, accepted_stages, terminal_rescue_steps

            candidate_progress = min(
                1.0,
                progress + step_size,
            )

            delta_lambda = (
                candidate_progress - progress
            )

            total_attempts += 1

            predicted_node_duals, predicted_graph_duals = (
                self._continuation_predict_duals_single(
                    raw_logits,
                    node_mask,
                    state,
                    delta_lambda,
                )
            )

            candidate = self._solve_stage(
                raw_logits * candidate_progress,
                target_degrees,
                node_mask,
                node_duals=predicted_node_duals.detach(),
                graph_duals=predicted_graph_duals.detach(),
                minimum_iterations=min(
                    self.config.continuation_min_iterations,
                    self.config.max_iterations,
                ),
            )

            # v2.4.7 numerical solver revision:
            # At the true lambda=1 continuation proposal only, a stalled
            # diagonal corrector receives an existing exact full-Hessian
            # detached dual warm start. Final acceptance still comes from
            # the ordinary differentiable _solve_stage at unchanged raw
            # logits, objective, and tolerance.
            if (
                not bool(candidate.converged.all())
                and candidate_progress >= 1.0
                and self.config.max_iterations >= 32
            ):
                (
                    rescue_node_duals,
                    rescue_graph_duals,
                    rescue_steps,
                ) = self._full_hessian_warm_start_single(
                    raw_logits,
                    target_degrees,
                    node_mask,
                    node_duals=predicted_node_duals.detach(),
                    graph_duals=predicted_graph_duals.detach(),
                )
                terminal_rescue_steps += int(rescue_steps)

                rescued_candidate = self._solve_stage(
                    raw_logits,
                    target_degrees,
                    node_mask,
                    node_duals=rescue_node_duals.detach(),
                    graph_duals=rescue_graph_duals.detach(),
                    minimum_iterations=min(
                        self.config.continuation_min_iterations,
                        self.config.max_iterations,
                    ),
                )

                if bool(rescued_candidate.converged.all()):
                    candidate = rescued_candidate

            if bool(candidate.converged.all()):
                progress = candidate_progress
                state = candidate
                accepted_stages += 1
                rejected_since_progress = 0

                if progress >= 1.0:
                    return state, accepted_stages, terminal_rescue_steps

                step_size = min(
                    1.0 - progress,
                    step_size * 1.5,
                )

                continue

            rejected_since_progress += 1
            step_size *= 0.5

            if step_size < effective_min_step:
                # v2.4.8 numerical solver revision:
                # If continuation stalls at the scale-aware minimum step
                # before lambda=1, rescue the smallest rejected proposal with
                # the existing exact full-Hessian dual warm start.  The
                # scientific objective, candidate lambda, and tolerance are
                # unchanged; final acceptance still comes from _solve_stage.
                if (
                    candidate_progress < 1.0
                    and self.config.max_iterations >= 32
                ):
                    candidate_logits = raw_logits * candidate_progress
                    (
                        rescue_node_duals,
                        rescue_graph_duals,
                        rescue_steps,
                    ) = self._full_hessian_warm_start_single(
                        candidate_logits,
                        target_degrees,
                        node_mask,
                        node_duals=predicted_node_duals.detach(),
                        graph_duals=predicted_graph_duals.detach(),
                    )
                    terminal_rescue_steps += int(rescue_steps)

                    rescued_candidate = self._solve_stage(
                        candidate_logits,
                        target_degrees,
                        node_mask,
                        node_duals=rescue_node_duals.detach(),
                        graph_duals=rescue_graph_duals.detach(),
                        minimum_iterations=min(
                            self.config.continuation_min_iterations,
                            self.config.max_iterations,
                        ),
                    )

                    if bool(rescued_candidate.converged.all()):
                        progress = candidate_progress
                        state = rescued_candidate
                        accepted_stages += 1
                        rejected_since_progress = 0
                        step_size = min(
                            1.0 - progress,
                            delta_lambda * 1.5,
                        )
                        continue

                return candidate, accepted_stages, terminal_rescue_steps

        return state, accepted_stages, terminal_rescue_steps


    def _full_hessian_warm_start_single(
        self,
        raw_logits: Tensor,
        target_degrees: Tensor,
        node_mask: Tensor,
        *,
        node_duals: Tensor,
        graph_duals: Tensor,
        max_steps: int = 32,
    ) -> tuple[Tensor, Tensor, int]:
        """Build a robust warm start with the exact dual Hessian.

        This is a numerical hotfix path only.  It is entered *after* the normal
        direct and continuation solvers have failed, and it does not alter the
        projection objective or tolerance.  The warm-start optimization is done
        in float64 under ``no_grad`` using Newton directions for the exact
        convex dual and an Armijo line search.  We then return to ``_solve_stage``
        at the true raw affinity so the final accepted projection remains on the
        ordinary differentiable code path.
        """
        if raw_logits.shape[0] != 1:
            raise ValueError("full-Hessian warm start expects a single graph")

        with torch.no_grad():
            original_dtype = raw_logits.dtype
            raw = 0.5 * (raw_logits + raw_logits.transpose(1, 2))
            raw = raw.to(dtype=torch.float64)
            target = target_degrees.to(dtype=torch.float64)
            mask = node_mask
            active_index = torch.nonzero(mask[0], as_tuple=False).flatten()
            count = int(active_index.numel())
            if count < 2:
                return node_duals, graph_duals, 0

            alpha = node_duals.to(dtype=torch.float64).clone()
            gamma = graph_duals.to(dtype=torch.float64).clone()
            triangle = torch.triu_indices(
                count, count, offset=1, device=raw.device
            )
            identity = torch.eye(count, dtype=torch.float64, device=raw.device)

            def evaluate(alpha_value: Tensor, gamma_value: Tensor):
                local_alpha = alpha_value[0, active_index]
                local_raw = raw[0][active_index][:, active_index]
                logits = (
                    local_raw
                    + local_alpha[:, None]
                    + local_alpha[None, :]
                    + gamma_value[0, 0]
                )
                logits = 0.5 * (logits + logits.transpose(0, 1))
                probabilities = torch.sigmoid(logits)
                probabilities.fill_diagonal_(0.0)
                degrees = probabilities.sum(dim=-1)
                local_target = target[0, active_index]
                gradient = degrees - local_target
                objective = (
                    torch.nn.functional.softplus(
                        logits[triangle[0], triangle[1]]
                    ).sum()
                    - (local_target * local_alpha).sum()
                    - 0.5 * local_target.sum() * gamma_value[0, 0]
                )
                return probabilities, gradient, objective

            steps_used = 0
            target_residual = 0.5 * self.config.tolerance
            for step_index in range(max_steps):
                probabilities, gradient, objective = evaluate(alpha, gamma)
                if float(gradient.abs().max()) <= target_residual:
                    break

                weights = probabilities * (1.0 - probabilities)
                hessian = torch.diag(weights.sum(dim=-1)) + weights
                regularization = max(
                    1e-10,
                    1e-12 * float(hessian.diagonal().max().clamp_min(1.0)),
                )
                hessian = hessian + regularization * identity
                try:
                    direction = torch.linalg.solve(hessian, -gradient)
                except RuntimeError:
                    direction = torch.linalg.lstsq(
                        hessian, (-gradient)[:, None]
                    ).solution[:, 0]

                directional_derivative = float((gradient * direction).sum())
                step_size = 1.0
                accepted = False
                for _ in range(24):
                    candidate_alpha = alpha.clone()
                    candidate_alpha[0, active_index] = (
                        alpha[0, active_index] + step_size * direction
                    )
                    # Keep dual magnitudes numerically centered without changing
                    # any pair logit: alpha_i <- alpha_i-m, gamma <- gamma+2m.
                    mean_value = candidate_alpha[0, active_index].mean()
                    candidate_alpha[0, active_index] -= mean_value
                    candidate_gamma = gamma + 2.0 * mean_value
                    _, _, candidate_objective = evaluate(
                        candidate_alpha, candidate_gamma
                    )
                    armijo = float(objective) + (
                        1e-4 * step_size * directional_derivative
                    )
                    if float(candidate_objective) <= armijo:
                        alpha = candidate_alpha
                        gamma = candidate_gamma
                        accepted = True
                        break
                    step_size *= 0.5

                if not accepted:
                    break
                steps_used = step_index + 1

            return (
                alpha.to(dtype=original_dtype),
                gamma.to(dtype=original_dtype),
                steps_used,
            )

    def forward(
        self,
        raw_logits: Tensor,
        target_degrees: Tensor,
        node_mask: Tensor,
    ) -> ProjectionResult:
        self._validate(raw_logits, target_degrees, node_mask)
        direct = self._solve_stage(raw_logits, target_degrees, node_mask)
        if bool(direct.converged.all()):
            used = torch.zeros(
                raw_logits.shape[0], dtype=torch.bool, device=raw_logits.device
            )
            stages = torch.zeros(
                raw_logits.shape[0], dtype=torch.int64, device=raw_logits.device
            )
            return ProjectionResult(
                projected_logits=direct.projected_logits,
                probabilities=direct.probabilities,
                node_duals=direct.node_duals,
                graph_duals=direct.graph_duals,
                max_degree_residual=direct.max_degree_residual,
                iterations=direct.iterations,
                converged=direct.converged,
                used_continuation=used,
                continuation_stages=stages,
                used_full_hessian_warm_start=torch.zeros_like(used),
                full_hessian_warm_start_steps=torch.zeros_like(stages),
            )

        states: list[_ProjectionState] = []
        used_rows: list[Tensor] = []
        stage_rows: list[Tensor] = []
        polish_used_rows: list[Tensor] = []
        polish_step_rows: list[Tensor] = []
        maximum_iterations = direct.iterations
        for index in range(raw_logits.shape[0]):
            if bool(direct.converged[index]):
                state = _ProjectionState(
                    projected_logits=direct.projected_logits[index : index + 1],
                    probabilities=direct.probabilities[index : index + 1],
                    pair_mask=direct.pair_mask[index : index + 1],
                    node_duals=direct.node_duals[index : index + 1],
                    graph_duals=direct.graph_duals[index : index + 1],
                    max_degree_residual=direct.max_degree_residual[index : index + 1],
                    converged=direct.converged[index : index + 1],
                    iterations=direct.iterations,
                )
                stage_count = 0
                used_value = False
                polish_used = False
                polish_steps = 0
            else:
                # v2.4.3 numerical solver revision:
                #
                # For a row that fails the ordinary direct solve, first use
                # the existing exact full-Hessian dual solver only to build
                # a robust detached warm start.  The accepted final state is
                # still produced by the ordinary differentiable _solve_stage
                # at the true raw logits and with the original tolerance.
                #
                # If this robust route still fails, preserve adaptive
                # continuation as the fallback.
                stage_count = 0
                used_value = False
                polish_used = False
                polish_steps = 0

                if self.config.max_iterations >= 32:
                    warm_node_duals, warm_graph_duals, polish_steps = (
                        self._full_hessian_warm_start_single(
                            raw_logits[index : index + 1],
                            target_degrees[index : index + 1],
                            node_mask[index : index + 1],
                            node_duals=direct.node_duals[
                                index : index + 1
                            ].detach(),
                            graph_duals=direct.graph_duals[
                                index : index + 1
                            ].detach(),
                        )
                    )

                    state = self._solve_stage(
                        raw_logits[index : index + 1],
                        target_degrees[index : index + 1],
                        node_mask[index : index + 1],
                        node_duals=warm_node_duals.detach(),
                        graph_duals=warm_graph_duals.detach(),
                        minimum_iterations=min(
                            self.config.continuation_min_iterations,
                            self.config.max_iterations,
                        ),
                    )
                    polish_used = True

                    if not bool(state.converged.all()):
                        (
                            state,
                            stage_count,
                            terminal_rescue_steps,
                        ) = self._continuation_solve_single(
                            raw_logits[index : index + 1],
                            target_degrees[index : index + 1],
                            node_mask[index : index + 1],
                        )
                        polish_steps += terminal_rescue_steps
                        used_value = True
                else:
                    (
                        state,
                        stage_count,
                        terminal_rescue_steps,
                    ) = self._continuation_solve_single(
                        raw_logits[index : index + 1],
                        target_degrees[index : index + 1],
                        node_mask[index : index + 1],
                    )
                    polish_steps += terminal_rescue_steps
                    polish_used = terminal_rescue_steps > 0
                    used_value = True

                maximum_iterations = max(
                    maximum_iterations,
                    state.iterations,
                )
            states.append(state)
            used_rows.append(
                torch.tensor([used_value], dtype=torch.bool, device=raw_logits.device)
            )
            stage_rows.append(
                torch.tensor([stage_count], dtype=torch.int64, device=raw_logits.device)
            )
            polish_used_rows.append(
                torch.tensor([polish_used], dtype=torch.bool, device=raw_logits.device)
            )
            polish_step_rows.append(
                torch.tensor([polish_steps], dtype=torch.int64, device=raw_logits.device)
            )

        projected_logits = torch.cat([state.projected_logits for state in states], dim=0)
        probabilities = torch.cat([state.probabilities for state in states], dim=0)
        node_duals = torch.cat([state.node_duals for state in states], dim=0)
        graph_duals = torch.cat([state.graph_duals for state in states], dim=0)
        max_degree_residual = torch.cat(
            [state.max_degree_residual for state in states], dim=0
        )
        converged = torch.cat([state.converged for state in states], dim=0)
        used_continuation = torch.cat(used_rows, dim=0)
        continuation_stages = torch.cat(stage_rows, dim=0)
        used_full_hessian_warm_start = torch.cat(polish_used_rows, dim=0)
        full_hessian_warm_start_steps = torch.cat(polish_step_rows, dim=0)

        if not bool(converged.all()):
            raise ProjectionConvergenceError(max_degree_residual, self.config.tolerance)

        return ProjectionResult(
            projected_logits=projected_logits,
            probabilities=probabilities,
            node_duals=node_duals,
            graph_duals=graph_duals,
            max_degree_residual=max_degree_residual,
            iterations=maximum_iterations,
            converged=converged,
            used_continuation=used_continuation,
            continuation_stages=continuation_stages,
            used_full_hessian_warm_start=used_full_hessian_warm_start,
            full_hessian_warm_start_steps=full_hessian_warm_start_steps,
        )
