# SCOPE experiments

Run the commands below from this directory. All data, outputs and optional upstream source copies stay in the working directory. Use a fresh directory for each independent experiment. The scripts import the sibling SCOPE_core_code_public source tree directly.

## Environment and data-free checks

The recorded environment used Python 3.10.11, PyTorch 2.9.1 with CUDA 12.8 and the package versions in requirements.txt. Use a virtual environment. Install a compatible PyTorch build first. The SCOPE pipeline runs on CPU. Only the four neural comparator scripts require CUDA. Keep Python assertions enabled during experiments.

```sh
python -m pip install -r requirements.txt
python test_guard.py
python -O test_guard.py
python figures.py
```

The two guard checks exercise rollback and unsupported targets in both interpreter modes. Figure 3 enumerates all 5,005 six-edge subsets on six labeled vertices. A link joins realizations that differ by one two-edge switch at fixed triangle count. The enumeration checks 17 states, 29 links and eight links between the two one-triangle profiles. The drawings are saved as vector PDF, editable SVG and PNG under figures/.

## Run one complete SCOPE cell

Obtain the original [TUDataset](https://chrsmrrs.github.io/datasets/docs/datasets/) ZIP files. Keep original archive names and contents. For this example, place MSRC_21C.zip in the working directory. Use only trusted datasets and locally trained checkpoints.

```sh
python panel.py MSRC_21C
python -c "from train import run; raise SystemExit(0 if run(('MSRC_21C', 10, 42)) else 1)"
python run_scope.py MSRC_21C 10 42 generated/MSRC_21C_10_42.npz --audit
python overview.py
```

The base decoder uses 1,500 Adam updates, mini-batches of eight and a learning rate of 0.001. For each original cell the first generation run constructs four training walks and fits the linear and residual heads for 1,500 updates each. The selector is cached against the base checkpoint and split digest. A separate walk supplies evaluation candidates. The audit injects degree-preserving triangle drift when feasible at each of four boundaries and checks recovery. It is optional and never selects the winning graph.

Each output holds 64 labeled graphs. Crop adj[i] and initial[i] to the leading n by n block where n is the first entry in details[i]. The columns field describes the remaining quantities. A missing allocation error indicates empty integer support. An output path must be unused.

Figure 1 uses the 17th draw of this particular cell. The input glyph is schematic. The projected matrix, 45-node example, three candidate CDFs and scores are computed from the run. The plotting script checks the topology and selected index against the illustrated case before rendering. Different environments may produce different candidates.

## Full panel

Place AIDS.zip, DHFR.zip, FRANKENSTEIN.zip, MSRC_21C.zip and PTC_FR.zip here. The two training fractions are 10% and 25% of the 80% training pool, with seeds 42, 43 and 44. The integer argument to train.py controls worker count. Adjust it to available CPU and memory.

```sh
python panel.py
python train.py 2
python run_panel.py
```

To draw a new set of requests after fitting, use a different destination and append `--offset 100000` to run_scope.py. For conditional transfer, supply COIL-DEL.zip or Cuneiform.zip, use that dataset name at offset zero and fit the matching MSRC_21C cell first. These supplementary runs stay outside the main eight-method evaluation.

## Comparator dependencies

GraphRNN-S, GDSS, DiGress and GruM are topology-only adaptations under the matched training budget. They use graph size at sampling. SCOPE uses training-derived controls and extra ranking and search. The statistical controls use additional edge or degree information. Compare the complete pipelines under these conditions.

Obtain [GDSS](https://github.com/harryjo97/GDSS/tree/24cc490e0c5b39cbd265fda33ab2bc8b528d4454) and [DiGress](https://github.com/cvignac/DiGress/tree/bdfa10cdedc9e274c755ac17dc42d633ea8f5909) at the linked commits in separate directories outside this repository. Replace the two example paths below. The setup script verifies Git blob identities, copies only required modules and uses the equivalent diagonal fill for CUDA graph capture. It leaves the upstream checkouts unchanged. Consult the upstream licenses before redistribution.

```sh
python prepare_baselines.py /path/to/GDSS /path/to/DiGress
python controls.py
python graphrnn.py
python diffusion.py
python grum.py
```

The [GruM](https://github.com/harryjo97/GruM/tree/3501cbcce9d005ca0e4af0fb9fba0d13d6beacdf) adaptation uses joint node and edge bridges, a compact transformer and 1,000 sampling steps. Run each script as a separate process. Never commit the local dependency copies, graph archives or generated model files.

## Recompute comparisons and maps

```sh
python evaluate.py
python paired.py
python embed.py
python maps.py
```

The evaluator checks split identity, training budgets, padding, graph validity and the relevant invariants. Two implementations must agree on each MMD to within 1e-7. Results are written to results/.

- cells.csv contains 240 matched rows. MMD values are unscaled. Divide connected counts by 64 to obtain proportions. Final denotes SCOPE, Switch denotes HH-switch, and Gnm denotes G(n,m).
- tests.csv reports comparator minus SCOPE. Two-sided sign tests exclude ties within 1e-7 and use Holm correction across the 21 reported cell comparisons. Dataset-level tests use five blocks. The reported comparator subset was selected after exploratory analysis.
- features.csv holds 13 descriptors per graph. PCA and t-SNE standardize features jointly within each dataset over all eight methods and the union of unique held-out indices. The maps are descriptive. Use `python maps.py --zh` for Chinese labels with Microsoft YaHei installed.
