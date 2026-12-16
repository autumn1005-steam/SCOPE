import numpy as np, networkx as nx
from scipy.spatial.distance import cdist


def summarize(adjs):
    vectors = [[], [], []]
    for a in adjs:
        a = a.astype("float64")
        d = a.sum(1)
        n = len(d)
        assert not np.any(np.diag(a)) and np.array_equal(a, a.T)
        # Fast independent degree and local clustering. Spectral bins require the same summation order as the released evaluator.
        vectors[0].append(np.bincount(d.astype(int), minlength=512))
        c = ((a @ a) * a).sum(1) / np.maximum(1, d * (d - 1))
        vectors[1].append(np.histogram(c, 100, range=(0, 1))[0])
        inv = np.zeros_like(d)
        inv[d > 0] = 1 / np.sqrt(d[d > 0])
        L = np.eye(n) - inv[:, None] * a * inv[None, :]
        L[d == 0, d == 0] = 0.0
        vectors[2].append(np.histogram(np.linalg.eigvalsh(L), 200, range=(-1e-5, 2.0))[0])
    out = []
    for vv, bw in zip(vectors, [1.0, 0.1, 1.0]):
        a = np.array(vv, float)
        out.append(np.cumsum(a / a.sum(1)[:, None], 1) / (a.shape[1] * bw))
    return out


def kern(a, b):
    return np.exp(-0.5 * cdist(a, b, "cityblock") ** 2)


def within(x):
    k = kern(x, x)
    return k[np.triu_indices(len(k), 1)].mean()


features = "log_n mean_degree sd_degree max_degree isolates components giant density mean_clustering transitivity triangles heat_1 heat_5".split()


def descriptor(a):
    n = len(a)
    d = a.sum(1)
    x = a.astype(float)
    tri = (x @ x * x).sum(1)
    w = d * (d - 1)
    parts = [len(g) for g in nx.connected_components(nx.from_numpy_array(a))]
    s = 1 / np.sqrt(np.maximum(d, 1))
    e = np.linalg.eigvalsh(np.diag((d > 0).astype(float)) - s[:, None] * x * s[None, :])
    return [
        np.log(n),
        d.mean(),
        d.std(),
        d.max(),
        (d == 0).mean(),
        len(parts) / n,
        max(parts) / n,
        d.mean() / max(n - 1, 1),
        np.mean(tri / np.maximum(w, 1)),
        tri.sum() / max(w.sum(), 1),
        tri.sum() / (6 * n),
        np.exp(-e).mean(),
        np.exp(-5 * e).mean(),
    ]


from topogenfound.evaluation.graph_statistics import (
    degree_histogram,
    clustering_histogram,
    spectral_histogram,
)


def hists(arr):
    out = []
    for x in arr:
        g = nx.from_numpy_array(x)
        out.append([degree_histogram(g, 512), clustering_histogram(g), spectral_histogram(g)])
    return list(map(np.stack, zip(*out)))


def score(x, y, sigma):
    def f(a):
        return np.cumsum(a / a.sum(1, keepdims=True), 1)

    def ker(a, b):
        return np.exp(-0.5 * (cdist(f(a), f(b), "cityblock") / (a.shape[1] * sigma)) ** 2)

    def u(a):
        k = ker(a, a)
        return (k.sum() - np.trace(k)) / (len(k) * (len(k) - 1))

    return np.sqrt(max(0, u(x) + u(y) - 2 * ker(x, y).mean()))
