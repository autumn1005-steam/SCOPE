"""Orthographic diagrams. Run from this directory with Python, NumPy, Matplotlib, NetworkX and SciPy."""

from pathlib import Path
import itertools as it
import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, Polygon, Ellipse, FancyArrowPatch
from matplotlib.colors import to_rgb, to_hex
import numpy as np
import networkx as nx

D = Path("figures")
D.mkdir(exist_ok=True)
mpl.rcParams.update(
    {
        "font.family": ["Arial", "DejaVu Sans"],
        "font.size": 8,
        "pdf.fonttype": 42,
        "svg.fonttype": "none",
        "mathtext.fontset": "stix",
        "svg.hashsalt": "scope",
        "axes.unicode_minus": False,
    }
)
navy = "#142E45"
mute = "#435C70"
steel = "#547895"
blue = "#24659C"
cyan = "#087F79"
green = "#009788"
red = "#BD531F"
purple = "#63519C"
linegray = "#B3C6D0"
V = np.array


def tint(c, k, t="white"):
    return to_hex((1 - k) * V(to_rgb(c)) + k * V(to_rgb(t)))


def start(h):
    global fig, ax
    fig = plt.figure(figsize=(520 / 72, h / 72))
    ax = fig.add_axes([0, 0, 1, 1], xlim=(0, 520), ylim=(h, 0))
    ax.axis("off")


def text(x, y, s, sz=8, c=navy, b=False, ha="center", **kw):
    ax.text(
        x,
        y,
        s,
        fontsize=sz,
        color=c,
        fontweight=("bold" if b else "normal"),
        va="center",
        ha=ha,
        zorder=100,
        **kw,
    )


def path(ps, c, w=0.7, z=2, ls="-", a=1):
    ax.plot(
        *zip(*ps),
        color=c,
        lw=w,
        zorder=z,
        solid_capstyle="round",
        solid_joinstyle="round",
        ls=ls,
        alpha=a,
    )


def poly(ps, c, edge="none", w=0, z=1, a=1):
    ax.add_patch(
        Polygon(ps, closed=True, fc=c, ec=edge, lw=w, zorder=z, alpha=a, joinstyle="round")
    )


def circle(p, r, c, edge="none", w=0, z=5):
    ax.add_patch(Circle(p, r, fc=c, ec=edge, lw=w, zorder=z))


def ellipse(p, rx, ry, c, z=0, a=1):
    ax.add_patch(Ellipse(p, 2 * rx, 2 * ry, fc=c, ec="none", zorder=z, alpha=a))


def arrow(p, q, c=mute, w=1.05):
    ax.add_patch(
        FancyArrowPatch(
            p, q, color=c, lw=w, arrowstyle="-|>", mutation_scale=9, shrinkA=0, shrinkB=0, zorder=40
        )
    )


def ball(p, r, c, z=10, n=12):
    p = V(p)
    circle(p, r, c, "white", 0.98, z)
    for j in range(n):
        k = j / n
        col = tint(c, 0.44 * (1 - 2 * k), navy) if k < 0.5 else tint(c, 0.65 * ((k - 0.5) * 2) ** 2)
        circle(p + [-0.29 * k * r, -0.44 * k * r], r * (1 - 0.94 * k), col, z=z + 0.5 * k)


def rod(p, q, c, w=1.6, z=2):
    p, q = V(p), V(q)
    u = q - p
    v = V([u[1], -u[0]]) / np.linalg.norm(u)
    if v[1] > 0:
        v *= -1
    path([p, q], tint(c, 0.32, navy), w, z)
    path([p + 0.09 * w * v, q + 0.09 * w * v], c, 0.71 * w, z + 0.1)
    path([p + 0.17 * w * v, q + 0.17 * w * v], tint(c, 0.48), 0.22 * w, z + 0.2)


def save(name, desc):
    fig.savefig(D / (name + ".pdf"), metadata={"Title": desc, "CreationDate": None})
    fig.savefig(D / (name + ".svg"), metadata={"Title": desc, "Date": None})
    fig.savefig(D / (name + ".png"), dpi=440)
    fig.savefig(D / (name + "_view.png"), dpi=176)
    plt.close(fig)


def heading(x, x2, k, s, c):
    text(x, 7, k, 10, c, True, "left")
    text(x + 14, 7, s, 10, navy, True, "left")
    path([(x, 17), (x2, 17)], linegray, 0.64)
    path([(x, 17), (x + 11, 17)], c, 1.9)


def states():
    allE = list(it.combinations(range(6), 2))
    ids = []
    for e in it.combinations(allE, 6):
        if not np.array_equal(np.bincount(V(e).flatten(), minlength=6), [3, 1, 1, 3, 2, 2]):
            continue
        G = nx.Graph()
        G.add_nodes_from(range(6))
        G.add_edges_from(e)
        t = tuple(nx.triangles(G).values())
        m = sum(t) // 3
        cls = 0 if m == 0 else 3 if m == 2 else (1 if t[4] + t[5] == 2 else 2)
        ids.append((cls, e, t))
    rows = sorted(ids)
    assert [sum(r[0] == j for r in rows) for j in range(4)] == [6, 2, 8, 1]
    assert len(rows) == 17
    edges = [
        (i + 1, j + 1)
        for i, j in it.combinations(range(17), 2)
        if sum(rows[i][2]) == sum(rows[j][2]) and len(set(rows[i][1]) ^ set(rows[j][1])) == 4
    ]
    assert len(edges) == 29
    assert (7, 11) in edges and sum(i in (7, 8) and j >= 9 for i, j in edges) == 8
    return rows, edges


rows, edges = states()
cols = [blue, red, cyan, "#66528A"]


def solid(coords, faces, cen, sc):
    pts = {
        i: V(cen)
        + V(
            [
                (x + (0.58 if len(coords) == 6 else 0.27) * z) * sc,
                (y - (0.42 if len(coords) == 6 else 0.56) * z + 0.042 * x) * sc,
            ]
        )
        for i, (x, y, z) in coords.items()
    }
    for fs, c, t in faces:
        poly([pts[k] for k in fs], tint(c, t), z=1, a=0.52)
    for i, j in edges:
        if i not in pts:
            continue
        col = cols[rows[i - 1][0]] if rows[i - 1][0] == rows[j - 1][0] else "#A25C36"
        depth = (coords[i][2] + coords[j][2]) / 2
        z = 5 - depth
        path([pts[i], pts[j]], "white", 3.7, z - 0.13)
        rod(pts[i], pts[j], tint(col, 0.48 if depth > 0.35 else 0.16), 1.85, z)
    for i, p in pts.items():
        c = cols[rows[i - 1][0]]
        ball(p, 7.5, c, n=24)
        text(*p, str(i), 7.8, "white", True)
    return pts


def mini(i, x, y, r=11.6):
    cls, e, t = rows[i - 1]
    c = cols[cls]
    coords = V([[x + r * np.sin(j * np.pi / 3), y - r * np.cos(j * np.pi / 3)] for j in range(6)])
    triangles = [
        abc
        for abc in it.combinations(range(6), 3)
        if all(ed in e for ed in it.combinations(abc, 2))
    ]
    for tri in triangles:
        poly(coords[list(tri)], tint(c, 0.78), z=1)
    for a, b in e:
        istri = any(a in tri and b in tri for tri in triangles)
        path(
            [coords[a], coords[b]],
            c if istri else "#526E83",
            1.16 if istri else 0.78,
            3 if istri else 2,
        )
    for j, p in enumerate(coords):
        circle(p, 1.69, c if t[j] else "white", c if t[j] else mute, 0.7, 7)


def space():
    start(238)
    heading(3, 171, "a", "No triangles", blue)
    heading(185, 409, "b", "One triangle", cyan)
    heading(423, 517, "c", "Two triangles", purple)
    for x, s in [
        (86, "6 graphs   /   9 switches"),
        (297, "10 graphs   /   20 switches"),
        (470, "1 graph   /   0 switches"),
    ]:
        text(x, 28, s, 8, mute)
    A = {
        j + 3 * i + 1: (x, y, z)
        for i, x in enumerate([-1.1, 1.1])
        for j, (y, z) in enumerate([(-0.91, 0.05), (0.60, 1), (0.60, -1)])
    }
    af = [
        ([1, 2, 3], blue, 0.76),
        ([1, 4, 5, 2], blue, 0.86),
        ([1, 4, 6, 3], blue, 0.69),
        ([4, 5, 6], blue, 0.79),
    ]
    solid(A, af, (86, 83), 36)
    B = {7: (-2.72, 0, 0), 8: (2.72, 0, 0)}
    for x, idx in [(-1.29, [9, 10, 12, 11]), (1.29, [14, 13, 15, 16])]:
        for i, (y, z) in zip(idx, [(-0.88, 1), (-0.88, -1), (0.88, -1), (0.88, 1)]):
            B[i] = (x, y, z)
    bf = [
        ([9, 10, 13, 14], cyan, 0.76),
        ([10, 12, 15, 13], cyan, 0.68),
        ([9, 11, 16, 14], cyan, 0.91),
        ([9, 10, 12, 11], cyan, 0.85),
        ([7, 9, 10], red, 0.72),
        ([7, 10, 12], red, 0.87),
        ([8, 13, 14], red, 0.72),
        ([8, 13, 15], red, 0.87),
    ]
    solid(B, bf, (297, 83), 26.5)
    ball((470, 69), 8.1, cols[3], n=24)
    text(470, 69, "17", 7.9, "white", True)
    text(470, 94, "Isolated state", 8, mute)
    text(86, 139, "Below target", 8.3, blue, True)
    text(297, 139, "Target count retained", 8.3, cyan, True)
    text(470, 139, "Above target", 8.3, purple, True)
    path([(3, 151), (517, 151)], linegray, 0.65)
    for j, (i0, i1, l, r, title) in enumerate(
        [
            (1, 6, 3, 173, "Zero triangles"),
            (7, 8, 181, 236, "Profile A"),
            (9, 16, 244, 460, "Profile B"),
            (17, 17, 468, 517, "Two triangles"),
        ]
    ):
        c = cols[j]
        for i in range(i0, i1 + 1):
            x = l + (i - i0 + 0.5) * (r - l) / (i1 - i0 + 1)
            text(x, 162, str(i), 7.9, c, True)
            mini(i, x, 185)
        path([(l, 203), (r, 203)], c, 0.95)
        text((l + r) / 2, 213, title, 7.85, c, True)
        text(
            (l + r) / 2,
            228,
            [
                r"$(0,\,0,\,0,\,0)$",
                r"$(0,\,1/3,\,1,\,1)$",
                r"$(0,\,1/3,\,1/3,\,1)$",
                r"$(2/3,\,2/3,\,1,\,1)$",
            ][j],
            8.65,
            navy,
        )
    save("feasible", "Degree-preserving two-switches at fixed triangle count")


if __name__ == "__main__":
    space()
