from __future__ import annotations

import argparse
from dataclasses import replace
import json
from pathlib import Path
import sys

WORKTREE_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = WORKTREE_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from topogenfound.scope.protocol import (
    SCOPEMechanismProtocol,
    build_scope_jobs,
    scope_job_config_hash,
)
from topogenfound.scope.runner import (
    SCOPEExecutionOptions,
    dry_run_manifest,
    run_scope_job,
    write_stage_manifest,
)


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Run the frozen target-only SCOPE mechanism gate.")
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--target")
    parser.add_argument("--ratio", type=float)
    parser.add_argument("--seed", type=int)
    parser.add_argument("--method")
    parser.add_argument("--optimizer-steps", type=int)
    parser.add_argument("--generated-graphs", type=int)
    parser.add_argument("--resume", type=Path)
    parser.add_argument("--telemetry", action="store_true")
    parser.add_argument("--checkpoint-interval-steps", type=int, default=0)
    parser.add_argument("--projection-failure-capture", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    return parser


def main() -> None:
    args = _parser().parse_args()
    protocol = SCOPEMechanismProtocol.from_yaml(args.config)
    jobs = build_scope_jobs(
        protocol, data_root=args.data_root, output_root=args.output_root,
    )
    filters = {
        "target": args.target, "ratio": args.ratio,
        "seed": args.seed, "method": args.method,
    }
    selected = tuple(
        job for job in jobs
        if all(value is None or getattr(job, name) == value for name, value in filters.items())
    )
    if not selected:
        raise SystemExit("no SCOPE jobs matched the requested cell")
    overridden = tuple(
        replace(
            job,
            optimizer_steps=args.optimizer_steps or job.optimizer_steps,
            generated_graphs=args.generated_graphs or job.generated_graphs,
        )
        for job in selected
    )
    selected = tuple(
        replace(job, config_hash=scope_job_config_hash(job)) for job in overridden
    )
    if args.dry_run:
        print(json.dumps(dry_run_manifest(jobs), indent=2, sort_keys=True))
        return
    execution_options = SCOPEExecutionOptions(
        telemetry_enabled=args.telemetry,
        checkpoint_interval_steps=args.checkpoint_interval_steps,
        projection_failure_capture_enabled=args.projection_failure_capture,
    )
    runs = tuple(
        run_scope_job(
            job, device=args.device,
            resume_from=args.resume if len(selected) == 1 else None,
            execution_options=execution_options,
        )
        for job in selected
    )
    manifest = write_stage_manifest(
        args.output_root / "stage_manifest.json",
        protocol=protocol, runs=runs, jobs=selected,
    )
    print(manifest)


if __name__ == "__main__":
    main()
