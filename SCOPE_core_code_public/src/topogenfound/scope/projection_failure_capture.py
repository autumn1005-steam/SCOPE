from __future__ import annotations

from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from hashlib import sha256
import os
from pathlib import Path
import time
from typing import Sequence

import torch
from torch import Tensor, nn

from .projection import ProjectionConvergenceError
from .telemetry import append_jsonl, atomic_write_json


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _sha256_file(path: Path) -> str:
    digest = sha256()
    with Path(path).open("rb") as handle:
        while True:
            block = handle.read(1024 * 1024)
            if not block:
                break
            digest.update(block)
    return digest.hexdigest()


def _atomic_torch_save(path: Path, payload: dict[str, object]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    torch.save(payload, temporary)
    with temporary.open("rb") as handle:
        os.fsync(handle.fileno())
    os.replace(temporary, path)


def _optional_tensor_list(value) -> list[object] | None:
    if value is None:
        return None
    return value.detach().cpu().tolist()


@dataclass(frozen=True)
class ProjectionFailureCaptureConfig:
    enabled: bool = False


class ProjectionFailureCapture:
    """Detached execution diagnostics for projection-bearing forwards."""

    def __init__(
        self,
        directory: Path,
        *,
        config: ProjectionFailureCaptureConfig,
        protocol_hash: str | None = None,
    ) -> None:
        self.directory = Path(directory)
        self.config = config
        self.protocol_hash = protocol_hash

        self._step: int | None = None
        self._role: str | None = None
        self._batch_graph_ids: tuple[str, ...] = ()
        self._role_started_perf: float | None = None

        self._raw_logits: Tensor | None = None
        self._target_degrees: Tensor | None = None
        self._node_mask: Tensor | None = None
        self._projection_config: dict[str, object] | None = None

    @property
    def projection_trace_path(self) -> Path:
        return self.directory / "projection_trace.jsonl"

    @property
    def failure_packet_path(self) -> Path:
        return self.directory / "projection_failure_input.pt"

    @property
    def failure_metadata_path(self) -> Path:
        return self.directory / "projection_failure.json"

    def attach(self, projection_module: nn.Module):
        if not self.config.enabled:
            return None
        return projection_module.register_forward_pre_hook(self._pre_hook)

    def enter_role(
        self,
        *,
        step: int,
        role: str,
        batch_graph_ids: Sequence[str],
    ) -> None:
        if not self.config.enabled:
            return
        self._step = int(step)
        self._role = str(role)
        self._batch_graph_ids = tuple(str(x) for x in batch_graph_ids)
        self._role_started_perf = time.perf_counter()
        self._clear_projection_input()

    def _pre_hook(self, module: nn.Module, inputs) -> None:
        if not self.config.enabled or self._role is None:
            return
        if len(inputs) < 3:
            raise ValueError(
                "projection pre-hook expects raw logits, target degrees, node mask"
            )

        raw_logits, target_degrees, node_mask = inputs[:3]
        if not (
            isinstance(raw_logits, Tensor)
            and isinstance(target_degrees, Tensor)
            and isinstance(node_mask, Tensor)
        ):
            raise TypeError("projection inputs must be tensors")

        self._raw_logits = raw_logits.detach()
        self._target_degrees = target_degrees.detach()
        self._node_mask = node_mask.detach()

        projection_config = getattr(module, "config", None)
        self._projection_config = (
            asdict(projection_config)
            if projection_config is not None
            else {}
        )

    def _context_payload(self) -> dict[str, object]:
        return {
            "step": self._step,
            "role": self._role,
            "batch_graph_ids": list(self._batch_graph_ids),
            "protocol_hash": self.protocol_hash,
        }

    def _input_summary(self) -> dict[str, object]:
        if (
            self._raw_logits is None
            or self._target_degrees is None
            or self._node_mask is None
        ):
            return {
                "raw_logit_abs_max": None,
                "node_counts": None,
                "target_degree_min": None,
                "target_degree_max": None,
            }

        raw = self._raw_logits
        target = self._target_degrees
        mask = self._node_mask
        active_target = target[mask]

        return {
            "raw_logit_abs_max": float(raw.abs().max().detach().cpu()),
            "node_counts": (
                mask.to(torch.int64).sum(dim=1).detach().cpu().tolist()
            ),
            "target_degree_min": (
                None
                if active_target.numel() == 0
                else float(active_target.min().detach().cpu())
            ),
            "target_degree_max": (
                None
                if active_target.numel() == 0
                else float(active_target.max().detach().cpu())
            ),
        }

    def record_success(self, projection_result) -> None:
        if not self.config.enabled:
            return

        residuals = projection_result.max_degree_residual.detach().cpu()
        elapsed = (
            None
            if self._role_started_perf is None
            else max(0.0, time.perf_counter() - self._role_started_perf)
        )

        append_jsonl(
            self.projection_trace_path,
            {
                "schema_version": "scope-projection-trace-v1",
                "utc": _utc_now(),
                "status": "PASS",
                **self._context_payload(),
                "role_elapsed_seconds": elapsed,
                "iterations": int(projection_result.iterations),
                "max_degree_residual": float(residuals.max()),
                "degree_residuals": residuals.tolist(),
                "used_continuation": _optional_tensor_list(
                    projection_result.used_continuation
                ),
                "continuation_stages": _optional_tensor_list(
                    projection_result.continuation_stages
                ),
                "used_full_hessian_warm_start": _optional_tensor_list(
                    projection_result.used_full_hessian_warm_start
                ),
                "full_hessian_warm_start_steps": _optional_tensor_list(
                    projection_result.full_hessian_warm_start_steps
                ),
                **self._input_summary(),
                "residual_trajectory_status": (
                    "DEFERRED_TO_OFFLINE_REPLAY_FROM_FROZEN_INPUT_PACKET_IF_NEEDED"
                ),
                "continuation_proposal_rejection_status": (
                    "NOT_EXPOSED_BY_FROZEN_PROJECTION_REFERENCE"
                ),
            },
        )
        self._clear_role()

    def record_failure(self, error: ProjectionConvergenceError) -> None:
        if not self.config.enabled:
            return
        if (
            self._raw_logits is None
            or self._target_degrees is None
            or self._node_mask is None
        ):
            raise RuntimeError(
                "projection failure occurred without captured projection inputs"
            )
        if self.failure_packet_path.exists() or self.failure_metadata_path.exists():
            raise FileExistsError(
                "immutable projection failure packet already exists"
            )

        residuals = error.max_degree_residual.detach().cpu().reshape(-1)
        failure_row = (
            None
            if residuals.numel() == 0
            else int(torch.argmax(residuals).item())
        )
        failure_graph_id = (
            None
            if failure_row is None
            or failure_row >= len(self._batch_graph_ids)
            else self._batch_graph_ids[failure_row]
        )

        packet: dict[str, object] = {
            "schema_version": "scope-projection-failure-input-v1",
            **self._context_payload(),
            "raw_logits": (
                self._raw_logits.detach().cpu().contiguous().clone()
            ),
            "target_degrees": (
                self._target_degrees.detach().cpu().contiguous().clone()
            ),
            "node_mask": (
                self._node_mask.detach().cpu().contiguous().clone()
            ),
            "projection_config": dict(self._projection_config or {}),
            "error_type": type(error).__name__,
            "error_message": str(error),
            "max_degree_residual": residuals.clone(),
            "tolerance": float(error.tolerance),
        }
        _atomic_torch_save(self.failure_packet_path, packet)
        packet_sha = _sha256_file(self.failure_packet_path)

        elapsed = (
            None
            if self._role_started_perf is None
            else max(0.0, time.perf_counter() - self._role_started_perf)
        )
        summary = self._input_summary()

        metadata: dict[str, object] = {
            "schema_version": "scope-projection-failure-metadata-v1",
            "utc": _utc_now(),
            **self._context_payload(),
            "role_elapsed_seconds": elapsed,
            "error_type": type(error).__name__,
            "error_message": str(error),
            "tolerance": float(error.tolerance),
            "degree_residuals": residuals.tolist(),
            "max_degree_residual": (
                None
                if residuals.numel() == 0
                else float(residuals.max())
            ),
            "failure_row": failure_row,
            "failure_graph_id": failure_graph_id,
            "packet_path": str(self.failure_packet_path),
            "packet_sha256": packet_sha,
            **summary,
            "residual_trajectory_status": (
                "DEFERRED_TO_OFFLINE_REPLAY_FROM_IMMUTABLE_PACKET"
            ),
            "solver_mutation": False,
        }
        atomic_write_json(self.failure_metadata_path, metadata)

        append_jsonl(
            self.projection_trace_path,
            {
                "schema_version": "scope-projection-trace-v1",
                "utc": _utc_now(),
                "status": "FAILED",
                **self._context_payload(),
                "role_elapsed_seconds": elapsed,
                "iterations": None,
                "max_degree_residual": metadata["max_degree_residual"],
                "degree_residuals": metadata["degree_residuals"],
                "used_continuation": None,
                "continuation_stages": None,
                "used_full_hessian_warm_start": None,
                "full_hessian_warm_start_steps": None,
                **summary,
                "failure_row": failure_row,
                "failure_graph_id": failure_graph_id,
                "packet_sha256": packet_sha,
                "residual_trajectory_status": (
                    metadata["residual_trajectory_status"]
                ),
            },
        )
        self._clear_role()

    def abort_role(self) -> None:
        if self.config.enabled:
            self._clear_role()

    def _clear_projection_input(self) -> None:
        self._raw_logits = None
        self._target_degrees = None
        self._node_mask = None
        self._projection_config = None

    def _clear_role(self) -> None:
        self._step = None
        self._role = None
        self._batch_graph_ids = ()
        self._role_started_perf = None
        self._clear_projection_input()
