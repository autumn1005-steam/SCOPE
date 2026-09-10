from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
import sys

WORKTREE_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = WORKTREE_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from topogenfound.scope.audit import (
    audit_cell_rows,
    collect_cell_rows,
    compare_reproducibility,
)


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Audit the frozen SCOPE target-only mechanism gate."
    )
    parser.add_argument("--primary-root", type=Path, required=True)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--rerun-root", type=Path)
    return parser


def _write_csv(path: Path, rows: list[dict[str, object]]) -> None:
    fieldnames = sorted({key for row in rows for key in row})
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            serializable = {
                key: json.dumps(value, sort_keys=True) if isinstance(value, (dict, list)) else value
                for key, value in row.items()
            }
            writer.writerow(serializable)


def _write_markdown(path: Path, payload: dict[str, object]) -> None:
    result = payload["audit"]
    science = result["science"]
    protocol = result["protocol"]
    lines = [
        "# SCOPE Target-Only Mechanism Audit",
        "",
        f"**Decision:** `{result['decision']}`",
        "",
        "## Protocol",
        "",
        f"- Matrix complete: {protocol['matrix_complete']}",
        f"- Boundary passed: {protocol['boundary_passed']}",
        f"- Reproducibility passed: {protocol['reproducibility_passed']}",
        "",
        "## Scientific gates",
        "",
        f"- No collapse: {science['no_collapse']}",
        f"- Density responsive cells: {science['density_responsive_cells']}/18",
        f"- Degree responsive cells: {science['degree_responsive_cells']}/18 (need >=15)",
        f"- Residual responsive cells: {science['residual_responsive_cells']}/18 (need >=12)",
        f"- Projection passed: {science['projection_passed']}",
        f"- Topology noninferiority: {science['topology_noninferiority']}",
        f"- Targets with >=2 improved metrics: {science['targets_with_two_improved_metrics']}/3 (need >=2)",
        "",
        "## Expected-to-hard gap",
        "",
        "Per-cell expected-vs-hard projection diagnostics are stored in `scope_cells.csv` "
        "and the source `projection_evidence.json` files. They are diagnostic only and do "
        "not alter the preregistered thresholds.",
        "",
    ]
    path.write_text("\n".join(lines))


def main() -> None:
    args = _parser().parse_args()
    rows = collect_cell_rows(args.primary_root, data_root=args.data_root)
    if args.rerun_root is None:
        reproducibility_passed = False
        reproducibility = {"reason": "--rerun-root not supplied"}
    else:
        reproducibility_passed, reproducibility = compare_reproducibility(
            args.primary_root, args.rerun_root
        )
    result = audit_cell_rows(rows, reproducibility_passed=reproducibility_passed)
    payload = {
        "audit": result.to_dict(),
        "reproducibility": reproducibility,
        "cell_count": len(rows),
    }
    output = args.output_dir
    output.mkdir(parents=True, exist_ok=True)
    (output / "scope_mechanism_audit.json").write_text(
        json.dumps(payload, indent=2, sort_keys=True) + "\n"
    )
    _write_csv(output / "scope_cells.csv", rows)
    _write_markdown(output / "SCOPE_MECHANISM_AUDIT.md", payload)
    print(result.decision)
    raise SystemExit(0 if result.decision == "SCOPE_TARGET_ONLY_PASS" else 2)


if __name__ == "__main__":
    main()
