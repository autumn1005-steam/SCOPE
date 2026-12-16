import math
from scipy.spatial import ConvexHull
from scipy.spatial.distance import cdist
from matplotlib.colors import LinearSegmentedColormap
from figures import (
    V,
    np,
    nx,
    it,
    navy,
    mute,
    steel,
    blue,
    cyan,
    red,
    purple,
    tint,
    start,
    text,
    path,
    poly,
    ball,
    arrow,
    save,
    heading,
    Path,
)
from scipy.optimize import minimize

with np.load(Path("panel/MSRC_21C_10_42/example.npz")) as data:
    z = dict(data)
if len(z["A"]) != 45 or len(z["scores"]) != 3 or np.argmax(z["scores"]) != 1:
    raise ValueError(
        "The overview expects the archived 45-node example with three candidates and G2 selected."
    )
if [nx.number_connected_components(nx.from_numpy_array(z[k])) for k in ["A", "B"]] != [4, 1] or any(
    sum(nx.triangles(nx.from_numpy_array(z[k])).values()) != 210 for k in ["A", "B"]
):
    raise ValueError("Example does not match the reported topology.")
A = z["A"]
B = z["B"]
P = z["P"]
pa = [sorted(v) for v in nx.connected_components(nx.from_numpy_array(A))]


def layout():
    # A common coordinate system, projected from a 3D spring layout.
    g = nx.from_numpy_array(A)
    core = g.subgraph(pa[0])
    best = 1e9
    for seed in range(12):
        u = nx.spring_layout(core, dim=3, seed=seed, iterations=170)
        q = V([u[v] for v in pa[0]])
        for j in range(18):
            a = j * math.pi / 18
            r = q @ V([[np.cos(a), 0, np.sin(a)], [0, 1, 0], [-np.sin(a), 0, np.cos(a)]])
            pos = r[:, :2].copy()
            pos = (pos - pos.min(0)) / np.ptp(pos, axis=0) * [96, 56]
            dis = cdist(pos, pos) + np.eye(len(pos)) * 150
            cost = np.sum(np.clip(9 - dis, 0, None) ** 2)
            if cost < best:
                best = cost
                init = pos
                heights = r[:, 2].copy()
    data = np.zeros((45, 3))
    data[pa[0], :2] = init + [11, 7]
    data[pa[0], 2] = heights
    for k, (group, center) in enumerate(zip(pa[1:], [(134, 11), (134, 33), (134, 55)])):
        for j, i in enumerate(group):
            theta = 2 * np.pi * j / len(group) + [0.28, 0.13, 0.32][k]
            data[i] = [
                center[0] + 10 * np.cos(theta),
                center[1] + 8.8 * np.sin(theta),
                np.cos(theta),
            ]
    # Equalize local node clearances without moving any vertices between stages.
    initial = data[:, :2].copy()
    E = V(list(core.edges()))

    def energy(flat):
        p = flat.reshape(-1, 2)
        r = cdist(p, p) + np.eye(45) * 120
        cost = (
            ((p - initial) ** 2).sum() * 0.48
            + ((p[E[:, 0]] - p[E[:, 1]]) ** 2).sum() * 0.14
            + np.square(np.maximum(10 - r, 0)).sum() * 7
        )
        return cost

    # Analytical derivatives keep the optimization deterministic.
    def grad(flat):
        p = flat.reshape(-1, 2)
        r = cdist(p, p) + np.eye(45) * 120
        h = p[E[:, 0]] - p[E[:, 1]]
        out = (p - initial) * 0.96 + 28 * (
            np.minimum(r - 10, 0)[:, :, None] * (p[:, None] - p[None]) / r[:, :, None]
        ).sum(axis=1)
        np.add.at(out, E[:, 0], 0.28 * h)
        np.add.at(out, E[:, 1], -0.28 * h)
        return out.flatten()

    data[:, :2] = minimize(energy, initial.flatten(), jac=grad, method="L-BFGS-B").x.reshape(-1, 2)

    # Spread the large component across the drawing plane.
    q = data[pa[0], :2]
    data[pa[0], :2] = (q - q.min(0)) / np.ptp(q, axis=0) * [98, 60] + [8, 6]
    # Refinement to keep new inter-component edges clear of unrelated vertices.
    cross = V(
        [(i, j) for i, j in zip(*np.where(np.triu(B))) if not any(i in g and j in g for g in pa)]
    )
    k, l = cross.T
    u, v = np.where(np.triu(A | B))
    weights = np.where(A[u, v], 0.17, 0.9)
    template = data[:, :2].copy()
    bounds = [
        ((4, 103), (5, 61))
        if i in pa[0]
        else (
            (116, 150),
            [(5, 17), (26, 40), (49, 61)][next(k for k, g in enumerate(pa[1:]) if i in g)],
        )
        for i in range(len(A))
    ]
    bounds = sum([list(w) for w in bounds], [])

    def fun(w):
        p = w.reshape(-1, 2)
        dc = p - template
        r = cdist(p, p) + np.eye(len(p)) * 100 + 1e-9
        q = p[u] - p[v]
        cost = (
            (dc**2).sum() * 0.18
            + (weights[:, None] * q**2).sum()
            + np.square(np.maximum(10.6 - r, 0)).sum() * 25
        )
        grad = dc * 0.36 + 100 * (
            np.minimum(r - 10.6, 0)[:, :, None] * (p[:, None] - p[None]) / r[:, :, None]
        ).sum(axis=1)
        np.add.at(grad, u, 2 * weights[:, None] * q)
        np.add.at(grad, v, -2 * weights[:, None] * q)
        e = p[l] - p[k]
        ref = p[:, None] - p[k]
        t = np.clip((ref * e).sum(-1) / (e**2).sum(-1), 0, 1)
        delta = ref - e * t[:, :, None]
        dist = np.linalg.norm(delta, axis=-1) + 1.0e-8
        dist[k, np.arange(len(k))] = 100
        dist[l, np.arange(len(k))] = 100
        gap = np.minimum(dist - 5.3, 0)
        cost += np.sum(gap**2) * 120
        push = delta * (240 * gap / dist)[:, :, None]
        grad += push.sum(1)
        np.add.at(grad, k, (-(1 - t)[:, :, None] * push).sum(0))
        np.add.at(grad, l, (-t[:, :, None] * push).sum(0))
        return cost, grad.ravel()

    opts = []
    for j in range(7):
        ini = template.copy()
        if j % 2:
            ini[pa[0], 0] = 110 - ini[pa[0], 0]
        ini += np.random.default_rng(j).normal(0, 4, size=ini.shape)
        opt = minimize(
            fun, ini.flatten(), jac=True, method="L-BFGS-B", bounds=bounds, options={"maxiter": 200}
        )
        if np.isfinite(opt.fun):
            opts.append(opt)
    pos = min(opts, key=lambda o: o.fun).x.reshape(-1, 2)
    pos = (pos - pos.min(0)) / np.ptp(pos, axis=0) * [152, 57] + [1, 5]
    data[:, :2] = pos
    return data


def schematic():
    # A shared pair network. Each group of hidden units is abbreviated.
    for y, l, s, c in [
        (43, "Plan", r"$s$", blue),
        (62, "Residual", r"$z$", cyan),
        (81, "Noise", r"$\epsilon$", purple),
    ]:
        text(3, y, l, 7.8, navy, False, "left")
        for j in range(6):
            x = 37 + j * 3.5
            poly(
                [(x, y - 3.6), (x + 3, y - 3.6), (x + 3, y + 3.6), (x, y + 3.6)],
                tint(c, [0.12, 0.47, 0.66, 0.32, 0.05, 0.46][j]),
            )
            poly(
                [(x, y - 3.6), (x + 1.5, y - 5), (x + 4.5, y - 5), (x + 3, y - 3.6)], tint(c, 0.69)
            )
            poly(
                [(x + 3, y - 3.6), (x + 4.5, y - 5), (x + 4.5, y + 2.3), (x + 3, y + 3.6)],
                tint(c, 0.18, navy),
            )
    layers = [
        [(60, j) for j in (43, 62, 81)],
        [(80, v) for v in (40, 51, 62, 73, 84)],
        [(105, v) for v in (40, 51, 62, 73, 84)],
        [(128, 62)],
    ]
    for n, (g, h) in enumerate(zip(layers, layers[1:])):
        for a, b in it.product(g, h):
            path([a, b], tint(blue, 0.50 if n == 1 else 0.34), 0.48)
    for g in layers[1:-1]:
        for p in g:
            ball(p, 3.35, blue)
    ball((128, 62), 4.25, navy)
    text(140, 62, r"$S$", 11, navy)
    text(92.5, 28, "Shared pair MLP", 8.2, blue, True)
    path([(128, 68), (128, 97), (80, 97)], blue, 0.95)
    arrow((80, 97), (80, 113), blue)
    text(34, 104, "Projection", 8, blue, True)


def plane():
    order = np.array([i for part in pa for i in part])
    prob = P[np.ix_(order, order)]
    org = V([5, 154])
    u = V([92, 32])
    v = V([54, -38])
    w = V([0, 5])

    def pos(i, j):
        return org + u * i / 45 + v * j / 45

    poly([org, org + u, org + u + w, org + w], tint(blue, 0.42))
    poly([org + u, org + u + v, org + u + v + w, org + u + w], tint(blue, 0.05))
    palette = LinearSegmentedColormap.from_list(
        "p", ["#F0F6FA", "#B3D9ED", "#4F9ED5", "#155F9E", "#072F55"]
    )
    for i in range(45):
        for j in range(45):
            poly(
                [pos(i, j), pos(i + 1.018, j), pos(i + 1.018, j + 1.018), pos(i, j + 1.018)],
                palette(prob[i, j]),
                z=3,
            )
    path([org, org + u, org + u + v, org + v, org], blue, 0.65, 4)
    for i in [32, 36, 41]:
        path([pos(i, 0), pos(i, 45)], "white", 0.49, 5)
        path([pos(0, i), pos(45, i)], "white", 0.49, 5)
    text(78, 201, "Edge probability", 8, navy)
    text(39, 213, "0", 7.3, mute)
    text(117, 213, "1", 7.3, mute)
    for i in range(50):
        poly(
            [
                (46 + i * 1.28, 211),
                (46 + (i + 1) * 1.28, 211),
                (46 + (i + 1) * 1.28, 215),
                (46 + i * 1.28, 215),
            ],
            palette(i / 49),
        )


def graph(data, adj, base, after):
    p = data[:, :2] + [183, base]

    def grp(k):
        return next(i for i, r in enumerate(pa) if k in r)

    # The same four original components have identical coordinates in both views.
    for g in pa:
        q = p[g]
        centre = q.mean(0)
        hull = q[ConvexHull(q).vertices]
        hull = centre + (hull - centre) * ([1.13, 1.20] if len(g) > 10 else [1.41, 1.51])
        poly(hull, "#F0F6F7" if after else "#EEF4F8", z=0)
    for i, j in zip(*np.where(np.triu(adj, 1))):
        if grp(i) != grp(j):
            continue
        k = (data[i, 2] + data[j, 2]) / 2
        col = cyan if after else steel
        path([p[i], p[j]], tint(col, 0.29 + 0.22 * k), 0.84 - 0.14 * k, 2 - k)
    for i, j in zip(*np.where(np.triu(adj, 1))):
        if grp(i) == grp(j):
            continue
        path([p[i], p[j]], "white", 2.55, 5)
        path([p[i], p[j]], red, 1.34, 6)
    for i in np.argsort(-data[:, 2]):
        col = cyan if after else blue
        ball(p[i], 2.79 - 0.38 * data[i, 2], col, z=10, n=9)


def waterfall():
    xs = (z["cdfs"] - z["ref"]) * 50
    text(443, 29, "Spectral CDF residuals", 8.3, purple, True)
    for i, (base, c) in enumerate(zip([63, 105, 147], [steel, purple, steel])):
        x0 = 395 - 3 * i
        y0 = base

        def project(x, y=0):
            return V([x0 + 111 * x, y0 - 10 * x - 4.3 * y])

        l = project(0)
        r = project(1)
        off = V([5, -6])
        poly([l, r, r + off, l + off], tint(c, 0.89), tint(c, 0.47), 0.4)
        for t in np.linspace(0, 1, 9):
            path([project(t), project(t) + off], tint(c, 0.61), 0.38)
        yy = np.repeat(xs[i], 2)
        xx = np.repeat(np.arange(129) / 128, 2)[1:-1]
        coords = V([project(a, b) for a, b in zip(xx, yy)])
        for sign in [-1, 1]:
            poly(
                [l, *[project(a, sign * max(0, sign * b)) for a, b in zip(xx, yy)], r],
                tint(c, 0.54 if i == 1 else 0.69),
                z=4,
            )
        path([l, r], tint(c, 0.2), 0.6, 5)
        path(coords, c, 1 if i == 1 else 0.91, 6)
        text(l[0] - 8, l[1] - 2, r"$G_" + str(i + 1) + "$", 9, c, True)
        if i == 2:
            for t in [0, 0.5, 1]:
                text(*(project(t) + [0, 20]), str(round(t * 2)), 7.2, mute)
    text(508, 156, r"$\lambda$", 9, mute)
    text(442, 181, "Ranker scores", 8, navy, True)
    for j, sc in enumerate(z["scores"]):
        x = 394 + 48 * j
        c = purple if j == 1 else mute
        text(x, 195, r"$G_" + str(j + 1) + "$", 8.6, c)
        text(x, 208, ("%.2f" % sc).replace("-", "−"), 8.5, c, j == 1)
        if j == 1:
            path([(x - 16, 216), (x + 16, 216)], purple, 1.5)


def overview():
    start(248)
    heading(3, 152, "a", "Pair preferences", blue)
    heading(178, 343, "b", "Structural repair", cyan)
    heading(366, 517, "c", "Spectral ranking", purple)
    schematic()
    plane()
    data = layout()
    text(260, 29, "Stage A   /   4 components", 8.25, mute, True)
    graph(data, A, 42, False)
    arrow((250, 116), (250, 133), cyan, 1.15)
    text(239, 124, "DCLR", 8, cyan, True, "right")
    text(260, 124, "+ compensation", 8, cyan, True, "left")
    graph(data, B, 136, True)
    text(260, 213, "Repaired   /   1 component", 8.25, cyan, True)
    path([(148, 153), (164, 153), (164, 73)], mute, 1.06)
    arrow((164, 73), (181, 73))
    path([(340, 169), (355, 169), (355, 104)], mute, 1.06)
    arrow((355, 104), (365, 104))
    path([(374, 61), (368, 61), (368, 145), (374, 145)], mute, 0.78)
    waterfall()
    for x, y, cc in [(3, 152, blue), (178, 343, cyan), (366, 517, purple)]:
        path([(x, 224), (y, 224)], tint(cc, 0.55), 0.75)
    text(78, 236, r"$P=P^{\mathsf{T}},\quad P\mathbf{1}\approx b$", 10.3, blue)
    text(260, 236, r"$d=d^*,\quad \Delta=\Delta_A=70$", 10.3, cyan)
    text(442, 236, r"$\arg\max_j\,f_\phi(x_j)=2$", 10.3, purple)
    save("architecture", "SCOPE on a 45-vertex MSRC_21C request")


if __name__ == "__main__":
    overview()
