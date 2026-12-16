"""Evaluate all eight methods on identical held-out references and size requests."""

from panel import cells, folder, data, manifest, sha, Path, np, json
from metrics import features, descriptor, kern, within, summarize, hists, score
from guard import facts
import pandas as pd
from threadpoolctl import threadpool_limits

METHODS = ("GraphRNN-S", "GDSS", "DiGress", "GruM", "Gnm", "ChungLu", "Switch", "Final")


def sample_file(c, method):
    p = folder(c)
    if method == "Final":
        return Path("generated") / (p.name + ".npz")
    if method in ("GDSS", "DiGress"):
        return p / (method + ".npz")
    return Path("baselines") / p.name / (method + ".npz")


def evaluate():
    if not __debug__:
        raise RuntimeError("Run evaluation with Python assertions enabled.")
    results = Path("results")
    results.mkdir(exist_ok=True)
    rows = []
    records = []
    graphs = []
    for d in sorted({c[0] for c in cells}):
        raw = data(d)
        test_ids = set()
        for c in [c for c in cells if c[0] == d]:
            _, r, s = c
            p = folder(c)
            file = p / "ids.json"
            m = json.loads(file.read_text())
            assert m == manifest(*c) and not set(m["test"]) & set(m["train"])
            test_ids.update(m["test"])
            req = [raw[j] for j in m["sample"]]
            ns = [len(g) for g in req]
            refs = [raw[i] for i in m["test"]]
            ref = hists(refs)
            ref2 = summarize(refs)
            k0 = [within(x) for x in ref2]
            source = sum(facts(g.astype(bool))[2] == 1 for g in req)
            for name in METHODS:
                with np.load(sample_file(c, name)) as f:
                    arr = f["adj"]
                    assert len(arr) == 64 and np.isin(arr, [0, 1]).all()
                    assert str(f["manifest"]) == sha(file)
                    assert all(not a[n:, :].any() and not a[:, n:].any() for a, n in zip(arr, ns))
                    if name == "Final":
                        assert int(f["offset"]) == 0 and tuple(json.loads(str(f["cell"]))) == c
                        assert np.array_equal(f["details"][:, 0], ns)
                        initial = f["initial"]
                    else:
                        assert int(f["optimizer_steps"]) == (
                            0 if name in ("Gnm", "ChungLu", "Switch") else 1500
                        )
                        if "n" in f:
                            assert np.array_equal(f["n"], ns)
                        if name == "GruM":
                            assert int(f["sampling_steps"]) == 1000
                gs = [g[:n, :n] for g, n in zip(arr, ns)]
                connected = 0
                for i, g in enumerate(gs):
                    deg, t, q = facts(g.astype(bool))
                    connected += int(q == 1)
                    if name == "Switch":
                        assert np.array_equal(deg, req[i].sum(1))
                    if name == "Gnm":
                        assert deg.sum() == req[i].sum()
                    if name == "Final":
                        n = ns[i]
                        base, tri, count = facts(initial[i, :n, :n])
                        assert np.array_equal(deg, base) and tri.sum() == t.sum() and q <= count
                    records.append([d, name, r, s, i, *descriptor(g)])
                    graphs.append([d, r, s, name, i, m["sample"][i], ns[i], int(deg.sum() // 2), q])
                val = hists(gs)
                val2 = summarize(gs)
                scores = [score(x, y, bw) for x, y, bw in zip(ref, val, [1, 0.1, 1])]
                chk = [
                    np.sqrt(max(0, u + within(y) - 2 * kern(x, y).mean()))
                    for u, x, y in zip(k0, ref2, val2)
                ]
                err = np.max(np.abs(np.array(scores) - chk))
                assert err < 1e-7, (c, name, err)
                rows.append([d, name, r, s, *scores, connected, source, err])
            print(c, flush=True)
        for i in sorted(test_ids):
            records.append([d, "Reference", 0, 0, i, *descriptor(raw[i])])
    assert len(rows) == 240 and len(graphs) == 15360 and len(records) == 17454
    pd.DataFrame(
        rows,
        columns="dataset method ratio seed degree clustering spectral connected source check_difference".split(),
    ).to_csv(results / "cells.csv", index=False)
    pd.DataFrame(
        graphs, columns="dataset ratio seed method draw train_id n edges components".split()
    ).to_csv(results / "graphs.csv", index=False)
    pd.DataFrame(
        records, columns=["dataset", "method", "ratio", "seed", "index"] + features
    ).to_csv(results / "features.csv", index=False)


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        evaluate()
