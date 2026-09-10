from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import time
from typing import Mapping, Sequence


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _canonical_json(payload: Mapping[str, object]) -> str:
    return json.dumps(
        dict(payload),
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    )


def atomic_write_json(
    path: Path,
    payload: Mapping[str, object],
) -> None:
    """Atomically replace a JSON file and fsync its contents."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    with temporary.open("w", encoding="utf-8") as handle:
        handle.write(_canonical_json(payload))
        handle.write("\n")
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(temporary, path)


def _append_jsonl_record(
    path: Path,
    payload: Mapping[str, object],
    *,
    fsync: bool,
) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(_canonical_json(payload))
        handle.write("\n")
        handle.flush()
        if fsync:
            os.fsync(handle.fileno())


def append_jsonl(
    path: Path,
    payload: Mapping[str, object],
) -> None:
    """Append exactly one canonical JSON object as one line."""
    _append_jsonl_record(Path(path), payload, fsync=False)


@dataclass(frozen=True)
class ExecutionTelemetryConfig:
    enabled: bool = False
    fsync_interval_steps: int = 10
    eta_window_steps: int = 50

    def __post_init__(self) -> None:
        if self.fsync_interval_steps < 1:
            raise ValueError("fsync_interval_steps must be positive")
        if self.eta_window_steps < 1:
            raise ValueError("eta_window_steps must be positive")


@dataclass(frozen=True)
class StepTiming:
    step: int
    seconds: float


@dataclass(frozen=True)
class ProjectionTiming:
    role: str
    seconds: float
    max_degree_residual: float | None = None
    iterations: int | None = None
    used_continuation: bool | None = None
    continuation_stages: int | None = None


class RunTelemetry:
    """Execution-only telemetry; never participates in scientific state."""

    def __init__(
        self,
        run_directory: Path,
        *,
        total_steps: int,
        config: ExecutionTelemetryConfig,
        protocol_hash: str | None = None,
    ) -> None:
        self.run_directory = Path(run_directory)
        self.total_steps = int(total_steps)
        self.config = config
        self.protocol_hash = protocol_hash

        self._run_started_perf: float | None = None
        self._last_step_completed_perf: float | None = None
        self._step_durations: list[float] = []
        self._completed_step = 0
        self._previous_event_hash = ""
        self._current_role: str | None = None
        self._current_batch_graph_ids: tuple[str, ...] = ()
        self._role_started_perf: float | None = None
        self._role_started_utc: str | None = None
        self._last_step_max_projection_seconds: float | None = None
        self._last_step_max_degree_residual: float | None = None
        self._latest_checkpoint_step: int | None = None

        self._restore_event_chain_tail()

    @property
    def progress_path(self) -> Path:
        return self.run_directory / "progress.json"

    @property
    def step_trace_path(self) -> Path:
        return self.run_directory / "step_trace.jsonl"

    @property
    def events_path(self) -> Path:
        return self.run_directory / "events.jsonl"

    def _restore_event_chain_tail(self) -> None:
        if not self.config.enabled or not self.events_path.exists():
            return
        last = ""
        with self.events_path.open("r", encoding="utf-8") as handle:
            for line in handle:
                if line.strip():
                    last = line
        if not last:
            return
        payload = json.loads(last)
        event_hash = payload.get("event_hash")
        if not isinstance(event_hash, str) or len(event_hash) != 64:
            raise ValueError("events.jsonl has an invalid tail hash")
        self._previous_event_hash = event_hash

    def _rolling_statistics(self) -> tuple[float | None, float | None]:
        recent = self._step_durations[-self.config.eta_window_steps :]
        if not recent:
            return None, None

        ordered = sorted(float(value) for value in recent)
        trimmed = ordered
        if len(ordered) >= 10:
            trim_count = int(len(ordered) * 0.10)
            if trim_count > 0 and 2 * trim_count < len(ordered):
                trimmed = ordered[trim_count : len(ordered) - trim_count]

        rolling = sum(trimmed) / float(len(trimmed))
        p95_index = max(0, math.ceil(0.95 * len(ordered)) - 1)
        conservative = ordered[p95_index]
        return rolling, conservative

    def _progress_payload(
        self,
        *,
        step: int,
        status: str,
        current_role: str | None,
        batch_graph_ids: Sequence[str],
    ) -> dict[str, object]:
        now = time.perf_counter()
        elapsed = (
            0.0
            if self._run_started_perf is None
            else max(0.0, now - self._run_started_perf)
        )
        role_elapsed = (
            None
            if current_role is None or self._role_started_perf is None
            else max(0.0, now - self._role_started_perf)
        )
        rolling, conservative = self._rolling_statistics()
        remaining = max(0, self.total_steps - self._completed_step)
        eta = None if rolling is None else float(remaining) * rolling
        eta_conservative = (
            None
            if conservative is None
            else float(remaining) * conservative
        )
        last_step = self._step_durations[-1] if self._step_durations else None
        progress_pct = (
            0.0
            if self.total_steps <= 0
            else 100.0 * float(self._completed_step) / float(self.total_steps)
        )
        return {
            "schema_version": "scope-runtime-telemetry-v1",
            "status": str(status),
            "step": int(step),
            "completed_step": int(self._completed_step),
            "total_steps": self.total_steps,
            "progress_pct": progress_pct,
            "elapsed_seconds": elapsed,
            "eta_seconds": eta,
            "eta_conservative_seconds": eta_conservative,
            "last_step_seconds": last_step,
            "rolling_step_seconds": rolling,
            "current_role": current_role,
            "role_started_utc": self._role_started_utc if current_role is not None else None,
            "role_elapsed_seconds": role_elapsed,
            "batch_graph_ids": [str(x) for x in batch_graph_ids],
            "max_projection_seconds_last_step": self._last_step_max_projection_seconds,
            "max_degree_residual_last_step": self._last_step_max_degree_residual,
            "latest_checkpoint_step": self._latest_checkpoint_step,
            "protocol_hash": self.protocol_hash,
            "updated_utc": _utc_now(),
        }

    def _write_progress(
        self,
        *,
        step: int,
        status: str,
        current_role: str | None,
        batch_graph_ids: Sequence[str],
    ) -> None:
        if not self.config.enabled:
            return
        atomic_write_json(
            self.progress_path,
            self._progress_payload(
                step=step,
                status=status,
                current_role=current_role,
                batch_graph_ids=batch_graph_ids,
            ),
        )

    def _append_event(
        self,
        *,
        event_type: str,
        payload: Mapping[str, object] | None = None,
        force_fsync: bool = False,
    ) -> None:
        if not self.config.enabled:
            return
        previous_hash = self._previous_event_hash
        event_without_hash: dict[str, object] = {
            "schema_version": "scope-events-v1",
            "event_type": str(event_type),
            "utc": _utc_now(),
            "protocol_hash": self.protocol_hash,
            "previous_event_hash": previous_hash,
        }
        if payload is not None:
            event_without_hash.update(dict(payload))
        canonical = _canonical_json(event_without_hash)
        event_hash = hashlib.sha256(
            (previous_hash + canonical).encode("utf-8")
        ).hexdigest()
        event = dict(event_without_hash)
        event["event_hash"] = event_hash
        _append_jsonl_record(self.events_path, event, fsync=force_fsync)
        self._previous_event_hash = event_hash

    def training_started(self, *, completed_step: int) -> None:
        self._completed_step = int(completed_step)
        if not self.config.enabled:
            return
        self.run_directory.mkdir(parents=True, exist_ok=True)
        started = time.perf_counter()
        self._run_started_perf = started
        self._last_step_completed_perf = started
        self._current_role = None
        self._current_batch_graph_ids = ()
        self._write_progress(
            step=self._completed_step,
            status="TRAINING",
            current_role=None,
            batch_graph_ids=(),
        )
        self._append_event(
            event_type="TRAINING_STARTED",
            payload={
                "completed_step": self._completed_step,
                "total_steps": self.total_steps,
            },
            force_fsync=True,
        )

    def enter_role(
        self,
        *,
        step: int,
        role: str,
        batch_graph_ids: Sequence[str],
    ) -> float:
        started_at = time.perf_counter()
        if not self.config.enabled:
            return started_at
        if self._run_started_perf is None:
            self._run_started_perf = started_at
            self._last_step_completed_perf = started_at
        self._current_role = str(role)
        self._current_batch_graph_ids = tuple(str(x) for x in batch_graph_ids)
        self._role_started_perf = started_at
        self._role_started_utc = _utc_now()
        self._write_progress(
            step=int(step),
            status="TRAINING",
            current_role=self._current_role,
            batch_graph_ids=self._current_batch_graph_ids,
        )
        return started_at

    def exit_role(
        self,
        *,
        step: int,
        role: str,
        started_at: float,
        projection_summary: Mapping[str, object] | None = None,
    ) -> float:
        finished_at = time.perf_counter()
        elapsed = max(0.0, finished_at - float(started_at))
        if not self.config.enabled:
            return elapsed
        if self._current_role != str(role):
            raise ValueError("telemetry role exit does not match current role")

        if projection_summary is not None:
            residual = projection_summary.get("max_degree_residual")
            if residual is not None:
                residual_value = float(residual)
                if (
                    self._last_step_max_degree_residual is None
                    or residual_value > self._last_step_max_degree_residual
                ):
                    self._last_step_max_degree_residual = residual_value
            projection_seconds = projection_summary.get("projection_seconds")
            if projection_seconds is not None:
                seconds_value = float(projection_seconds)
                if (
                    self._last_step_max_projection_seconds is None
                    or seconds_value > self._last_step_max_projection_seconds
                ):
                    self._last_step_max_projection_seconds = seconds_value

        batch_ids = self._current_batch_graph_ids
        self._current_role = None
        self._role_started_perf = None
        self._role_started_utc = None
        self._write_progress(
            step=int(step),
            status="TRAINING",
            current_role=None,
            batch_graph_ids=batch_ids,
        )
        return elapsed

    def complete_step(
        self,
        *,
        step: int,
        batch_graph_ids: Sequence[str],
        timings: Mapping[str, float],
        loss_total: float,
        loss_components: Mapping[str, float],
    ) -> None:
        self._completed_step = int(step)
        if not self.config.enabled:
            return

        completed_at = time.perf_counter()
        if self._last_step_completed_perf is None:
            step_seconds = (
                0.0
                if self._run_started_perf is None
                else max(0.0, completed_at - self._run_started_perf)
            )
        else:
            step_seconds = max(
                0.0,
                completed_at - self._last_step_completed_perf,
            )
        self._last_step_completed_perf = completed_at
        self._step_durations.append(step_seconds)

        trace_payload: dict[str, object] = {
            "schema_version": "scope-step-trace-v1",
            "step": int(step),
            "utc": _utc_now(),
            "batch_graph_ids": [str(x) for x in batch_graph_ids],
            "step_seconds": step_seconds,
            "timings": {
                str(key): float(value)
                for key, value in timings.items()
            },
            "loss_total": float(loss_total),
            "loss_components": {
                str(key): float(value)
                for key, value in loss_components.items()
            },
            "max_projection_seconds": self._last_step_max_projection_seconds,
            "max_degree_residual": self._last_step_max_degree_residual,
        }
        force_fsync = int(step) % self.config.fsync_interval_steps == 0
        _append_jsonl_record(
            self.step_trace_path,
            trace_payload,
            fsync=force_fsync,
        )
        self._append_event(
            event_type="STEP_COMPLETED",
            payload={
                "step": int(step),
                "batch_graph_ids": [str(x) for x in batch_graph_ids],
            },
            force_fsync=force_fsync,
        )
        self._current_role = None
        self._current_batch_graph_ids = tuple(str(x) for x in batch_graph_ids)
        self._role_started_perf = None
        self._role_started_utc = None
        self._write_progress(
            step=int(step),
            status="TRAINING",
            current_role=None,
            batch_graph_ids=self._current_batch_graph_ids,
        )
        self._last_step_max_projection_seconds = None
        self._last_step_max_degree_residual = None

    def checkpoint_created(
        self,
        *,
        step: int,
        path: Path,
        sha256: str,
    ) -> None:
        if not self.config.enabled:
            return
        self._latest_checkpoint_step = int(step)
        self._append_event(
            event_type="CHECKPOINT_CREATED",
            payload={
                "step": int(step),
                "path": str(Path(path)),
                "sha256": str(sha256),
            },
            force_fsync=True,
        )
        self._write_progress(
            step=int(step),
            status="TRAINING",
            current_role=None,
            batch_graph_ids=self._current_batch_graph_ids,
        )

    def training_completed(self, *, step: int) -> None:
        self._completed_step = int(step)
        if not self.config.enabled:
            return
        self._current_role = None
        self._role_started_perf = None
        self._role_started_utc = None
        self._append_event(
            event_type="TRAINING_COMPLETED",
            payload={"step": int(step)},
            force_fsync=True,
        )
        self._write_progress(
            step=int(step),
            status="COMPLETED",
            current_role=None,
            batch_graph_ids=self._current_batch_graph_ids,
        )
