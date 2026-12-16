"""Copy the required files from pinned GDSS and DiGress checkouts into a clean work directory."""

import argparse, hashlib
from pathlib import Path

FILES = {
    "GDSS/losses.py": "3a0caaba081b38cdff9f5eca49ee6121da96fd2a",
    "GDSS/models/ScoreNetwork_A.py": "53170e067d15d6890714bf8a183af42c38f6ae4e",
    "GDSS/models/ScoreNetwork_X.py": "5d5b6152b37cf0b3307750fde272d823783dd400",
    "GDSS/models/attention.py": "4baa1d56a8c754891de08a66a192efb7234ee733",
    "GDSS/models/layers.py": "1df50cba7b2a141eeeb2f019b7818c72de0a483a",
    "GDSS/sde.py": "51616f079b830494b0f8e416d8d33b5e2dd6862d",
    "GDSS/solver.py": "94e432994e0143b06a70579a341e9f745f9b2afa",
    "GDSS/utils/graph_utils.py": "adab1c5fea419ba4d781060fde1dc9752d6b6ee3",
    "DiGress/src/diffusion/__init__.py": "e69de29bb2d1d6434b8b29ae775ad8c2e48c5391",
    "DiGress/src/models/__init__.py": "e69de29bb2d1d6434b8b29ae775ad8c2e48c5391",
    "DiGress/src/models/layers.py": "d1b2950672fbe9c992044875b3f9018a697d76f5",
    "DiGress/src/models/transformer_model.py": "11f7ab573215336dbb844f9db80abffa669faa61",
}


def prepare(gdss, digress):
    roots = {"GDSS": gdss, "DiGress": digress}
    staged = {}
    for name, expected in FILES.items():
        key, relative = name.split("/", 1)
        raw = (roots[key] / relative).read_bytes()

        def git_id(b):
            return hashlib.sha1(b"blob %d\0" % len(b) + b).hexdigest()

        if git_id(raw) != expected:
            raw = raw.replace(b"\r\n", b"\n")
        if git_id(raw) != expected:
            raise ValueError("Wrong upstream revision or modified file: " + name)
        if name == "GDSS/models/layers.py":
            # Equivalent diagonal assignment for CUDA graph capture.
            before = b"adj[:, idx, idx] = 1 if not self.improved else 2"
            if raw.count(before) != 1:
                raise ValueError(name)
            raw = raw.replace(
                before, b"adj.diagonal(dim1=-2,dim2=-1).fill_(1 if not self.improved else 2)"
            )
        dst = Path(name)
        if dst.exists() and dst.read_bytes() != raw:
            raise FileExistsError(dst)
        staged[dst] = raw
    for dst, raw in staged.items():
        dst.parent.mkdir(parents=True, exist_ok=True)
        if not dst.exists():
            dst.write_bytes(raw)
    print("Verified", len(staged), "upstream source files.")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("gdss", type=Path)
    ap.add_argument("digress", type=Path)
    a = ap.parse_args()
    prepare(a.gdss, a.digress)
