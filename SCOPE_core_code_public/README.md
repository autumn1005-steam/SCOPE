# SCOPE: Core Research Implementation

This repository contains the core, data-free implementation of SCOPE for
few-shot, target-only graph generation with auditable structural control.

## Included

- `src/topogenfound/scope/`: symmetric decoding, feasibility projection,
  distributional local-closure redistribution (DCLR), hard realization,
  interventions, training, auditing, telemetry, and resumable execution.
- `src/topogenfound/data/`, `models/`, `structural/`, `training/`, and
  `evaluation/`: the supporting graph representations, decoder components,
  structural objectives, and frozen MMD evaluation utilities.
- `configs/`: public, path-independent protocol examples and v2.4.16
  ablation configurations.
- `tests/scope/`: regression tests for the core implementation.
- `scripts/`: command-line entry points for a mechanism run and audit.

## Explicitly excluded

Datasets, split manifests, checkpoints, generated graphs, experiment logs,
private machine paths, credentials, and paper-specific result tables are not
included. Supply those through your own data and artifact configuration.

## Installation

```text
python -m venv .venv
python -m pip install --upgrade pip
python -m pip install -e .
```

For a server environment, `requirements-server.txt` lists the runtime
dependencies. Select the appropriate PyTorch build for the host GPU before
installing the remaining packages.

## Verification

Run the verified CPU core regression subset:

```text
python -m pytest -q tests/scope/test_control.py tests/scope/test_decoder.py tests/scope/test_projection.py tests/scope/test_local_closure.py
```

This subset covers the decoder, symmetric projection, control protocol, and
local-closure redistribution. The historical protocol tests that exercise
the complete upstream stage-I artifact stack are retained in the source tree
but are not part of this data-free release gate.

The training entry point requires user-supplied paths and never downloads
data automatically:

```text
python scripts/run_scope_mechanism.py --help
python scripts/audit_scope_mechanism.py --help
```

## Reproducibility note

The source snapshot used for this public package is identified in
`SOURCE_VERSION.txt`. Results should be regenerated from the frozen protocol,
the supplied target-only training split, and the same evaluator revision;
checkpoints are intentionally kept outside this repository.

## License and attribution

No license is asserted by this package. Add the project authors' preferred
license and citation metadata before public distribution.
