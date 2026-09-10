import json

from topogenfound.scope.telemetry import ExecutionTelemetryConfig, RunTelemetry


def test_progress_exposes_current_training_role(tmp_path):
    telemetry = RunTelemetry(
        tmp_path,
        total_steps=100,
        config=ExecutionTelemetryConfig(enabled=True),
        protocol_hash="abc",
    )
    telemetry.training_started(completed_step=0)
    telemetry.enter_role(
        step=1,
        role="forward_baseline",
        batch_graph_ids=["g1", "g2"],
    )

    payload = json.loads((tmp_path / "progress.json").read_text())
    assert payload["status"] == "TRAINING"
    assert payload["step"] == 1
    assert payload["total_steps"] == 100
    assert payload["current_role"] == "forward_baseline"
    assert payload["batch_graph_ids"] == ["g1", "g2"]


def test_complete_step_appends_one_step_record(tmp_path):
    import json

    telemetry = RunTelemetry(
        tmp_path,
        total_steps=100,
        config=ExecutionTelemetryConfig(enabled=True),
        protocol_hash="abc",
    )

    telemetry.training_started(completed_step=0)

    telemetry.complete_step(
        step=1,
        batch_graph_ids=["g1", "g2"],
        timings={
            "forward_baseline": 0.25,
            "backward": 0.10,
            "optimizer": 0.05,
        },
        loss_total=1.5,
        loss_components={
            "base": 1.0,
            "mechanism": 0.5,
        },
    )

    trace_path = tmp_path / "step_trace.jsonl"
    assert trace_path.exists()

    rows = [
        json.loads(line)
        for line in trace_path.read_text(encoding="utf-8").splitlines()
    ]

    assert len(rows) == 1
    assert rows[0]["step"] == 1
    assert rows[0]["batch_graph_ids"] == ["g1", "g2"]
    assert rows[0]["loss_total"] == 1.5
    assert rows[0]["loss_components"] == {
        "base": 1.0,
        "mechanism": 0.5,
    }


def test_event_hash_chain_is_continuous(tmp_path):
    telemetry = RunTelemetry(
        tmp_path,
        total_steps=100,
        config=ExecutionTelemetryConfig(enabled=True),
        protocol_hash="abc",
    )

    telemetry.training_started(completed_step=0)

    telemetry.complete_step(
        step=1,
        batch_graph_ids=["g1", "g2"],
        timings={
            "forward_baseline": 0.25,
        },
        loss_total=1.5,
        loss_components={
            "base": 1.5,
        },
    )

    events_path = tmp_path / "events.jsonl"
    assert events_path.exists()

    rows = [
        json.loads(line)
        for line in events_path.read_text(
            encoding="utf-8"
        ).splitlines()
    ]

    assert len(rows) == 2

    assert rows[0]["event_type"] == "TRAINING_STARTED"
    assert rows[1]["event_type"] == "STEP_COMPLETED"

    assert isinstance(rows[0]["event_hash"], str)
    assert len(rows[0]["event_hash"]) == 64

    assert isinstance(rows[1]["event_hash"], str)
    assert len(rows[1]["event_hash"]) == 64

    assert (
        rows[1]["previous_event_hash"]
        == rows[0]["event_hash"]
    )


def test_eta_uses_recent_completed_steps(tmp_path, monkeypatch):
    # Deterministic fake wall clock.  The first two very slow steps must
    # fall outside eta_window_steps=10.  Of the remaining ten samples,
    # 10% trimming removes 1.0 and 100.0, leaving mean(2..9) = 5.5.
    clock = [0.0]

    monkeypatch.setattr(
        "topogenfound.scope.telemetry.time.perf_counter",
        lambda: clock[0],
    )

    telemetry = RunTelemetry(
        tmp_path,
        total_steps=14,
        config=ExecutionTelemetryConfig(
            enabled=True,
            eta_window_steps=10,
        ),
        protocol_hash="abc",
    )

    telemetry.training_started(completed_step=0)

    durations = [
        1000.0,
        1000.0,
        1.0,
        2.0,
        3.0,
        4.0,
        5.0,
        6.0,
        7.0,
        8.0,
        9.0,
        100.0,
    ]

    for step, duration in enumerate(durations, start=1):
        clock[0] += duration

        telemetry.complete_step(
            step=step,
            batch_graph_ids=[f"g{step}"],
            timings={
                "forward_baseline": duration,
            },
            loss_total=1.0,
            loss_components={
                "base": 1.0,
            },
        )

    progress = json.loads(
        (tmp_path / "progress.json").read_text(
            encoding="utf-8"
        )
    )

    # Recent window is:
    # [1,2,3,4,5,6,7,8,9,100]
    #
    # Sorted and 10%-trimmed:
    # [2,3,4,5,6,7,8,9]
    #
    # rolling mean = 5.5
    # remaining steps = 14 - 12 = 2
    # ETA = 2 * 5.5 = 11.0
    assert progress["completed_step"] == 12
    assert progress["step"] == 12
    assert progress["rolling_step_seconds"] == 5.5
    assert progress["eta_seconds"] == 11.0


def test_task2_contract_interfaces_and_terminal_progress(tmp_path, monkeypatch):
    from topogenfound.scope.telemetry import ProjectionTiming, StepTiming

    step_timing = StepTiming(step=1, seconds=0.25)
    projection_timing = ProjectionTiming(
        role="forward_baseline",
        seconds=0.20,
        max_degree_residual=0.001,
        iterations=8,
    )
    assert step_timing.step == 1
    assert step_timing.seconds == 0.25
    assert projection_timing.role == "forward_baseline"
    assert projection_timing.max_degree_residual == 0.001

    clock = [0.0]
    monkeypatch.setattr(
        "topogenfound.scope.telemetry.time.perf_counter",
        lambda: clock[0],
    )

    telemetry = RunTelemetry(
        tmp_path,
        total_steps=2,
        config=ExecutionTelemetryConfig(enabled=True),
        protocol_hash="abc",
    )
    telemetry.training_started(completed_step=0)
    started = telemetry.enter_role(
        step=1,
        role="forward_baseline",
        batch_graph_ids=["g1", "g2"],
    )
    clock[0] = 0.25
    elapsed = telemetry.exit_role(
        step=1,
        role="forward_baseline",
        started_at=started,
        projection_summary={
            "max_degree_residual": 0.001,
            "iterations": 8,
        },
    )
    assert elapsed == 0.25

    telemetry.complete_step(
        step=1,
        batch_graph_ids=["g1", "g2"],
        timings={"forward_baseline": elapsed},
        loss_total=1.0,
        loss_components={"base": 1.0},
    )
    telemetry.checkpoint_created(
        step=1,
        path=tmp_path / "checkpoint_step_0001.pt",
        sha256="f" * 64,
    )
    telemetry.training_completed(step=1)

    progress = json.loads((tmp_path / "progress.json").read_text())
    assert progress["status"] == "COMPLETED"
    assert progress["completed_step"] == 1
    assert progress["current_role"] is None
    assert progress["latest_checkpoint_step"] == 1

    events = [
        json.loads(line)
        for line in (tmp_path / "events.jsonl").read_text().splitlines()
    ]
    assert [row["event_type"] for row in events] == [
        "TRAINING_STARTED",
        "STEP_COMPLETED",
        "CHECKPOINT_CREATED",
        "TRAINING_COMPLETED",
    ]
