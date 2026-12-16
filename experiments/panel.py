import os, sys, json, hashlib
from pathlib import Path
from functools import lru_cache

os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"
import torch, numpy as np

torch.set_num_threads(1)
CORE = Path(__file__).resolve().parents[1] / "SCOPE_core_code_public"
sys.path.insert(0, str(CORE / "src"))
from topogenfound.scope.runner import (
    _effective_target_count_and_manifest,
    create_ratio_split,
    target_fewshot_view,
    ExtendedTUGraphRepository,
)

extra = ["COIL-DEL", "Cuneiform"]
sets = ["PTC_FR", "AIDS", "DHFR", "MSRC_21C", "FRANKENSTEIN"]
cells = [(d, r, s) for s in [42, 43, 44] for r in [10, 25] for d in sets]


def folder(cell):
    return Path("panel/%s_%s_%s" % cell)


def sha(f):
    return hashlib.sha256(Path(f).read_bytes()).hexdigest()


def manifest(d, r, s):
    n, h = _effective_target_count_and_manifest(d)
    part = create_ratio_split(d, n, s, h)
    tr = list(target_fewshot_view(part, ratio=r / 100, seed=s).indices)
    idx = torch.randint(len(tr), (64,), generator=torch.Generator().manual_seed(s + 509)).tolist()
    assert set(tr) <= set(part.train_indices)
    return dict(
        dataset=d,
        ratio=r,
        seed=s,
        train=tr,
        validation=list(part.validation_indices),
        test=list(part.test_indices),
        sample=[tr[i] for i in idx],
        sample_indices=idx,
        data_sha256=sha(d + ".zip"),
        split_hash=part.split_hash,
        manifest_hash=h,
        index_base=0,
    )


def records(d, r, s):
    p = folder((d, r, s))
    m = json.loads((p / "ids.json").read_text())
    assert m == manifest(d, r, s)
    repo = ExtendedTUGraphRepository(Path("tu"), feature_mode="constant")
    rec = repo.load_indices(d, m["train"], download=False, max_nodes=186)
    assert [x.graph_id for x in rec] == [f"{d}:{j}" for j in m["train"]]
    return p, rec, np.array(m["sample_indices"])


def split(d, r, s):
    p, rec, idx = records(d, r, s)
    return p, [x.adjacency.numpy().astype("uint8") for x in rec], idx


@lru_cache(None)
def data(d):
    repo = ExtendedTUGraphRepository(Path("tu"), feature_mode="constant")
    return {
        i: v.adjacency.numpy().astype("uint8") for i, v in enumerate(repo.load(d, download=False))
    }


if __name__ == "__main__":
    import zipfile
    from torch_geometric.datasets import TUDataset

    for d in sys.argv[1:] or sets:
        if d not in sets:
            raise ValueError(d)
        raw = Path("tu") / d / d / "raw"
        raw.mkdir(exist_ok=True, parents=True)
        with zipfile.ZipFile(d + ".zip") as z:
            for f in z.namelist():
                if f.endswith(".txt") and Path(f).name.startswith(d + "_"):
                    (raw / Path(f).name).write_bytes(z.read(f))
        if not list(raw.glob(d + "_A.txt")):
            raise ValueError("Missing raw TU files for " + d)
        ds = TUDataset(root=str(Path("tu") / d), name=d)
        print("count", d, len(ds), _effective_target_count_and_manifest(d)[0])
        assert len(ds) == _effective_target_count_and_manifest(d)[0]
        for c in [x for x in cells if x[0] == d]:
            p = folder(c)
            p.mkdir(exist_ok=True, parents=True)
            m = manifest(*c)
            (p / "ids.json").write_text(json.dumps(m, indent=1))
            _, rec, idx = records(*c)
            print(
                p,
                len(rec),
                len(m["validation"]),
                len(m["test"]),
                min(x.num_nodes for x in rec),
                max(x.num_nodes for x in rec),
                flush=True,
            )
