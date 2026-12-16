"""Post-projection decoding, compensation, marginal refinement and fault challenges."""

from panel import sets, split
from guard import State, facts
import networkx as nx
import numpy as np
from scipy.sparse.csgraph import connected_components
import topogenfound.scope.hard_projection as hp


def cc(a):
    return connected_components(a, directed=False, return_labels=False)


def participation(a):
    x = a.astype(np.int64)
    return (x @ x * x).sum(1) // 2


def verify(a, b):
    assert (
        np.array_equal(a.sum(1), b.sum(1))
        and np.array_equal(b.T, b)
        and b.dtype == bool
        and not b.diagonal().any()
    )
    assert participation(a).sum() == participation(b).sum()


def join(a):
    x = a.copy()
    while cc(x) > 1:
        g = nx.from_numpy_array(x)
        ids = {v: i for i, part in enumerate(nx.connected_components(g)) for v in part}
        bridges = {tuple(sorted(e)) for e in nx.bridges(g)}
        edges = [(i, j) for i, j in g.edges if not (x[i] & x[j]).any()]
        pair = next(
            (
                (i, j, k, l)
                for i, j in edges
                if (i, j) not in bridges
                for k, l in edges
                if ids[i] != ids[k]
            ),
            None,
        )
        if pair is None:
            break
        n = cc(x)
        i, j, k, l = pair
        x[i, j] = x[j, i] = x[k, l] = x[l, k] = False
        x[i, k] = x[k, i] = x[j, l] = x[l, j] = True
        assert cc(x) == n - 1
    verify(a, x)
    assert np.array_equal(participation(a), participation(x))
    return x


def hist(a):
    return hp._hard_distributional_local_closure_histogram(a)


def loss(a, t, m):
    return hp._distributional_local_closure_error(hist(a)[0], t, m) if m.any() else np.nan


def redistribute(a, p, t, m, protect):
    x = a.copy()
    d = x.sum(1)
    steps = 0
    reject = 0
    if not m.any():
        return x, 0, 0
    args = dict(target_histogram=t, active_mask=m, candidate_edges=64)
    while steps < 32:
        tr = participation(x)
        best = hp._best_neutral_distributional_local_closure_swap(x, p, tr, d, **args)
        if best is not None:
            y = x.copy()
            hp._apply_double_edge_swap(y, *best[:5])
            cost = 1
        elif steps + 2 <= 32:
            compound = hp._best_balanced_compound_distributional_local_closure_swap(
                x, p, tr, d, **args
            )
            if compound is None:
                break
            y = compound[0]
            cost = 2
        else:
            break
        verify(x, y)
        assert loss(y, t, m) < loss(x, t, m) - 1e-12
        if protect and cc(y) > cc(x):
            reject = 1
            break
        x = y
        steps += cost
    return x, steps, reject


def merge(a, t, m, cap=32):
    x = a.copy()
    start = loss(x, t, m)
    d = a.sum(1)
    count = cc(a)
    if count == 1:
        return a, 0, 0
    rng = np.random.default_rng(701)
    examined = 0
    for step in range(min(count - 1, 32)):
        g = nx.from_numpy_array(x)
        parts = sorted(nx.connected_components(g), key=len)
        bridges = {tuple(sorted(e)) for e in nx.bridges(g)}
        inner = [(i, j) for i, j in g.edges if i in parts[-1]]
        outside = [(i, j) for i, j in g.edges if i not in parts[-1]]
        com = x.astype(int) @ x.astype(int)
        cand = [
            (com[i, j] + com[k, l], rng.random(), i, j, k, l)
            for i, j in outside
            for k, l in inner
            if (i, j) not in bridges or (k, l) not in bridges
        ]
        cand.sort()
        best = None
        oldcc = cc(x)
        if not cand:
            break
        for gap, _, i, j, k, l in cand[:cap]:
            examined += 1
            b = x.copy()
            hp._apply_double_edge_swap(b, i, j, k, l, 1)
            if gap == 0:
                best = (loss(x, t, m), b)
                break
            edges = np.argwhere(np.triu(b, 1))
            vs = hp._vectorized_local_swap_candidates(b, np.zeros(b.shape), edges)
            for ori, (u, v, w, z, ok, inc, _) in enumerate(vs, 1):
                ids = np.where(ok & (inc == gap))[0]
                if len(ids) == 0:
                    continue
                for s in range(0, len(ids), 256):
                    ix = ids[s : s + 256]
                    u0, v0, w0, z0 = u[ix], v[ix], w[ix], z[ix]
                    if ori == 2:
                        w0, z0 = z0, w0
                    y = np.repeat(b[None], len(ix), axis=0)
                    r = np.arange(len(ix))
                    for p, q, val in [(u0, v0, 0), (w0, z0, 0), (u0, w0, 1), (v0, z0, 1)]:
                        y[r, p, q] = y[r, q, p] = val
                    if m.any():
                        f = y.astype(np.float32)
                        part = (f @ f * f).sum(2)
                        cl = part / np.maximum(d * (d - 1), 1)
                        bins = np.searchsorted(
                            hp.DISTRIBUTIONAL_CLOSURE_BIN_EDGES[1:-1], cl, side="left"
                        )
                        bucket = hp._hard_degree_strata(d)[0]
                        sc = np.zeros(len(ix))
                        for h in np.where(m)[0]:
                            idx = bins[:, bucket == h]
                            cnt = np.bincount(
                                (idx + r[:, None] * 8).ravel(), minlength=8 * len(ix)
                            ).reshape(-1, 8)
                            sc += np.abs(
                                np.cumsum(cnt / idx.shape[1] - t[h], axis=1)[:, :-1]
                            ) @ np.diff(hp._distributional_bin_centers_np())
                        sc /= m.sum()
                    else:
                        sc = np.zeros(len(ix))
                    for q in np.argsort(sc, kind="stable"):
                        if m.any() and sc[q] > start + 1e-12:
                            break
                        if best is not None and sc[q] >= best[0] - 1e-12:
                            break
                        if cc(y[q]) == oldcc - 1:
                            best = (sc[q], y[q].copy())
                            break
            if best is not None and (best[0] < start - 1e-8 or not m.any()):
                break
        if best is None:
            break
        x = best[1]
        verify(a, x)
        assert cc(x) == oldcc - 1 and (not m.any() or loss(x, t, m) <= start + 1e-12)
        if cc(x) == 1:
            break
    return x, count - cc(x), examined


def candidates(b, t, m, gap, limit, rng):
    d = b.sum(1)
    bucket = hp._hard_degree_strata(d)[0]
    edges = np.argwhere(np.triu(b, 1))
    vs = hp._vectorized_local_swap_candidates(b, np.zeros(b.shape), edges)
    best = None
    for ori, (u, v, w, z, ok, inc, _) in enumerate(vs, 1):
        ids = np.where(ok & (inc == gap))[0]
        for s in range(0, len(ids), 256):
            ix = ids[s : s + 256]
            a, f, k, l = u[ix], v[ix], w[ix], z[ix]
            if ori == 2:
                k, l = l, k
            y = np.repeat(b[None], len(ix), axis=0)
            r = np.arange(len(ix))
            for p, q, val in [(a, f, 0), (k, l, 0), (a, k, 1), (f, l, 1)]:
                y[r, p, q] = y[r, q, p] = val
            mat = y.astype(np.float32)
            cl = (mat @ mat * mat).sum(2) / np.maximum(d * (d - 1), 1)
            bins = np.searchsorted(hp.DISTRIBUTIONAL_CLOSURE_BIN_EDGES[1:-1], cl, side="left")
            sc = np.zeros(len(ix))
            for h in np.where(m)[0]:
                idx = bins[:, bucket == h]
                cnt = np.bincount((idx + r[:, None] * 8).ravel(), minlength=8 * len(ix)).reshape(
                    -1, 8
                )
                sc += np.abs(np.cumsum(cnt / idx.shape[1] - t[h], axis=1)[:, :-1]) @ np.diff(
                    hp._distributional_bin_centers_np()
                )
            sc /= max(m.sum(), 1)
            sc += rng.random(len(ix)) * 1e-10
            for q in np.argsort(sc):
                if best is not None and sc[q] >= best[0]:
                    break
                if cc(y[q]) <= limit:
                    best = (sc[q], y[q].copy())
                    break
    return None if best is None else best[1]


def bounded(g, t, m):
    start = loss(g, t, m)
    x = g.copy()
    rng = np.random.default_rng(4087)
    attempts = 0
    while cc(x) > 1 and attempts < 32:
        net = nx.from_numpy_array(x)
        parts = sorted(nx.connected_components(net), key=len)
        bridges = {tuple(sorted(e)) for e in nx.bridges(net)}
        inner = [(i, j) for i, j in net.edges if i in parts[-1]]
        outside = [(i, j) for i, j in net.edges if i not in parts[-1]]
        com = x.astype(int) @ x.astype(int)
        pairs = sorted(
            (com[i, j] + com[k, l], rng.random(), i, j, k, l)
            for i, j in outside
            for k, l in inner
            if (i, j) not in bridges or (k, l) not in bridges
        )
        limit = cc(x) - 1
        accepted = False
        for gap, _, i, j, k, l in pairs[: min(12, 32 - attempts)]:
            attempts += 1
            b = x.copy()
            hp._apply_double_edge_swap(b, i, j, k, l, 1 + int(rng.integers(2)))
            for step in range(8):
                if step or gap:
                    b = candidates(b, t, m, gap if not step else 0, limit, rng)
                if b is None:
                    break
                verify(g, b)
                if not m.any() or loss(b, t, m) <= start + 1e-12:
                    x = b
                    accepted = True
                    break
            if accepted:
                break
        if not accepted:
            break
    verify(g, x)
    return x, attempts


def connect_trial(a, t, m, seed):
    rng = np.random.default_rng(seed)
    x = a.copy()
    tri = int(participation(a).sum() // 3)
    while cc(x) > 1:
        net = nx.from_numpy_array(x)
        parts = sorted(nx.connected_components(net), key=len)
        bridges = {tuple(sorted(e)) for e in nx.bridges(net)}
        inner = [(i, j) for i, j in net.edges if i in parts[-1]]
        outside = [(i, j) for i, j in net.edges if i not in parts[-1]]
        com = x.astype(int) @ x.astype(int)
        pairs = sorted(
            (com[i, j] + com[k, l], rng.random(), i, j, k, l)
            for i, j in outside
            for k, l in inner
            if (i, j) not in bridges or (k, l) not in bridges
        )
        if not pairs:
            return None
        _, _, i, j, k, l = pairs[0]
        hp._apply_double_edge_swap(x, i, j, k, l, 1 + int(rng.integers(2)))
    for step in range(32):
        gap = tri - int(participation(x).sum() // 3)
        assert gap >= 0 and cc(x) == 1
        if gap == 0:
            if not m.any() or loss(x, t, m) <= loss(a, t, m) + 1e-12:
                return x
            if step % 4 != 3:
                y = candidates(x, t, m, 0, 1, rng)
                if y is not None:
                    x = y
                    continue
        edges = np.argwhere(np.triu(x, 1))
        vs = hp._vectorized_local_swap_candidates(x, np.zeros(x.shape), edges)
        options = []
        for ori, (u, v, w, z, ok, inc, _) in enumerate(vs, 1):
            ix = np.where(ok & (inc <= gap) & (inc >= (-1 if step % 4 == 3 else 0)))[0]
            if len(ix):
                val = inc[ix] + rng.random(len(ix)) * (3 if step % 4 == 3 else 1)
                ids = ix[np.argsort(-val)[:24]]
                options.extend(
                    (r, u[j], v[j], w[j], z[j], ori) for r, j in zip(np.sort(val)[::-1][:24], ids)
                )
        for _, i, j, k, l, ori in sorted(options, reverse=True):
            y = x.copy()
            hp._apply_double_edge_swap(y, i, j, k, l, ori)
            if cc(y) == 1:
                x = y
                break
        else:
            break
    if int(participation(x).sum() // 3) == tri and (
        not m.any() or loss(x, t, m) <= loss(a, t, m) + 1e-12
    ):
        return x
    return None


def rescue(a, t, m):
    for k in range(12):
        y = connect_trial(a, t, m, 727 + k)
        if y is not None:
            verify(a, y)
            assert cc(y) == 1 and (not m.any() or loss(y, t, m) <= loss(a, t, m) + 1e-12)
            return y, k + 1
    return a, 12


def profile(a):
    return np.histogram(
        list(nx.clustering(nx.from_numpy_array(a)).values()), bins=100, range=(0.0, 1.0)
    )[0].cumsum() / len(a)


def template(c):
    src = c if c[0] in sets else ("MSRC_21C", c[1], c[2])
    return np.mean([profile(a) for a in split(*src)[1]], axis=0)


def distance(x, ref):
    return np.abs(profile(x) - ref).mean()


def refine(a, tar, m, ref):
    if not m.any() or not participation(a).any():
        return a, 0
    d = a.sum(1)
    bucket = hp._hard_degree_strata(d)[0]
    x = a.copy()
    upper = loss(x, tar, m)
    num = 0
    rng = np.random.default_rng(732)
    for step in range(8):
        edges = np.argwhere(np.triu(x, 1))
        if len(edges) > 64:
            edges = edges[rng.choice(len(edges), 64, replace=False)]
        vs = hp._vectorized_local_swap_candidates(x, np.zeros(x.shape), edges)
        best = None
        curr = distance(x, ref)
        limit = cc(x)
        for ori, (u, v, w, z, ok, inc, _) in enumerate(vs, 1):
            ids = np.where(ok & (inc == 0))[0]
            for s in range(0, len(ids), 256):
                ix = ids[s : s + 256]
                i, j, k, l = u[ix], v[ix], w[ix], z[ix]
                if ori == 2:
                    k, l = l, k
                y = np.repeat(x[None], len(ix), axis=0)
                r = np.arange(len(ix))
                for p, q, val in [(i, j, 0), (k, l, 0), (i, k, 1), (j, l, 1)]:
                    y[r, p, q] = y[r, q, p] = val
                mat = y.astype(np.float32)
                cl = (mat @ mat * mat).sum(2) / np.maximum(d * (d - 1), 1)
                bins = np.searchsorted(hp.DISTRIBUTIONAL_CLOSURE_BIN_EDGES[1:-1], cl, side="left")
                sc = np.zeros(len(ix))
                for h in np.where(m)[0]:
                    idx = bins[:, bucket == h]
                    cnt = np.bincount(
                        (idx + r[:, None] * 8).ravel(), minlength=8 * len(ix)
                    ).reshape(-1, 8)
                    sc += np.abs(np.cumsum(cnt / idx.shape[1] - tar[h], axis=1)[:, :-1]) @ np.diff(
                        hp._distributional_bin_centers_np()
                    )
                sc /= m.sum()
                ix = np.where(sc <= upper + 1e-12)[0]
                if not len(ix):
                    continue
                code = np.searchsorted(np.linspace(0, 1, 101)[1:-1], cl[ix], side="right")
                counts = np.bincount(
                    (code + 100 * np.arange(len(ix))[:, None]).ravel(), minlength=100 * len(ix)
                ).reshape(-1, 100)
                dist = np.abs(counts.cumsum(1) / len(a) - ref).mean(1)
                for h in np.argsort(dist, kind="stable"):
                    if dist[h] >= curr - 1e-12 or (best is not None and dist[h] >= best[0] - 1e-12):
                        break
                    q = ix[h]
                    if cc(y[q]) == limit:
                        best = (dist[h], y[q].copy())
                        break
        if best is None:
            break
        x = best[1]
        num += 1
        verify(a, x)
        assert (
            cc(a) == cc(x) and loss(x, tar, m) <= upper + 1e-12 and distance(x, ref) < curr - 1e-12
        )
    return x, num


def require(cond, message):
    if not cond:
        raise RuntimeError(message)


def drift(a):
    e = np.argwhere(np.triu(a, 1))
    for orientation, params in enumerate(
        hp._vectorized_local_swap_candidates(a, np.zeros(a.shape), e), 1
    ):
        i, j, k, l, ok, delta, _ = params
        ids = np.flatnonzero(ok & (delta != 0))
        if len(ids):
            h = ids[0]
            b = a.copy()
            hp._apply_double_edge_swap(b, i[h], j[h], k[h], l[h], orientation)
            return b
    return None


def challenge(state, stage, draw, logs):
    prev = state.graph.copy()
    before = state.error
    bad = drift(prev)
    log = dict(draw=draw, stage=stage, eligible=bad is not None, restored=False)
    if bad is not None:
        a, t, _ = facts(prev)
        b, u, _ = facts(bad)
        require(np.array_equal(a, b) and t.sum() != u.sum(), "invalid fault construction")

        def corrupt(work):
            work[:] = bad
            return work

        passed = state.commit(stage, corrupt)
        require(not passed and state.events[-1]["reason"] == "triangles", "missed corruption")
        require(
            np.array_equal(prev, state.graph)
            and np.allclose(before, state.error, atol=1e-12, rtol=0, equal_nan=True),
            "inexact recovery",
        )
        log.update(restored=True, delta=int((u.sum() - t.sum()) // 3))
    logs.append(log)


def decode_one(a, degree, tar, prob, count, ref, i, audit, logs):
    st = State(a, degree, tar)
    if count == 1:
        st.commit("prejoin", join, "join")
    if audit:
        challenge(st, "dclr", i, logs)
    st.commit("dclr", lambda x: redistribute(x, prob, tar, st.mask, True)[0])
    if count == 1:
        st.commit("postjoin", join, "join")
    if audit:
        challenge(st, "compensation", i, logs)
    if count == 1:
        for name, op in [("merge", merge), ("path", bounded), ("rescue", rescue)]:
            if cc(st.graph) > 1:
                st.commit(name, lambda x: op(x, tar, st.mask)[0])
    if audit:
        challenge(st, "balance", i, logs)
    st.commit("balance", lambda x: refine(x, tar, st.mask, ref)[0])
    return st
