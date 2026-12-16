from panel import cells, sets, split, sha, Path, np
import networkx as nx

names = ["Gnm", "ChungLu", "Switch"]


def sample(a, kind, rng):
    n = len(a)
    d = a.sum(1).astype(int)
    m = int(d.sum() // 2)
    b = np.zeros((n, n), dtype=np.uint8)
    i, j = np.triu_indices(n, 1)
    moves = 0
    if kind == "Gnm":
        k = rng.choice(len(i), size=m, replace=False)
        b[i[k], j[k]] = 1
        b += b.T.copy()
    elif kind == "ChungLu":
        k = rng.random(len(i)) < np.minimum(1, d[i] * d[j] / max(1, 2 * m))
        b[i[k], j[k]] = 1
        b += b.T.copy()
    else:
        b = nx.to_numpy_array(
            nx.havel_hakimi_graph(d.tolist()), nodelist=list(range(n)), dtype=np.uint8
        )
        ix = np.argsort(b.sum(1), kind="stable")[np.argsort(np.argsort(d, kind="stable"))]
        b = b[np.ix_(ix, ix)]
        assert np.array_equal(b.sum(1), d)
        ed = list(zip(*np.where(np.triu(b, 1))))
        if m >= 2:
            seq = rng.integers([m, m - 1, 2], size=(10 * m, 3))
            for l, r, o in seq:
                r += int(r >= l)
                u, v = ed[l]
                w, x = ed[r]
                if o:
                    w, x = x, w
                if len({u, v, w, x}) < 4 or b[u, w] or b[v, x]:
                    continue
                b[u, v] = b[v, u] = b[w, x] = b[x, w] = 0
                b[u, w] = b[w, u] = b[v, x] = b[x, v] = 1
                ed[l], ed[r] = (u, w), (v, x)
                moves += 1
        assert np.array_equal(b.sum(1), d)
    if kind != "ChungLu":
        assert b.sum() == 2 * m
    return b, moves


if __name__ == "__main__":
    for c in cells:
        p, train, idx = split(*c)
        root = Path("baselines") / p.name
        root.mkdir(parents=True, exist_ok=True)
        for k, name in enumerate(names):
            arr = np.zeros((64, 186, 186), bool)
            counts = []
            ns = []
            for i, j in enumerate(idx):
                a = train[j]
                n = len(a)
                ns.append(n)
                b, m = sample(
                    a, name, np.random.default_rng([c[2], c[1], sets.index(c[0]), i, k, 6116])
                )
                arr[i, :n, :n] = b
                counts.append(m)
            np.savez_compressed(
                root / (name + ".npz"),
                adj=arr,
                n=ns,
                moves=counts,
                manifest=sha(p / "ids.json"),
                optimizer_steps=0,
            )
        print(c, flush=True)
    print("COMPLETE", flush=True)
