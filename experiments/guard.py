"""Independent integer support and per-stage invariant checks."""

import numpy as np
from scipy.sparse.csgraph import connected_components

edges = np.array([0, 1e-8, 0.05, 0.2, 0.35, 0.5, 0.7, 0.9, 1.000001])
centers = (edges[:-1] + edges[1:]) / 2
centers[0] = 0


def err(d, t, target):
    k = np.minimum(3, np.floor(4 * np.log1p(d) / np.log1p(max(d.max(), 2))))
    vals = []
    mask = np.zeros(4, bool)
    for row in range(4):
        s = (k == row) & (d >= 2)
        if not s.any() or not target[row].sum():
            continue
        mask[row] = True
        z = 2 * t[s] / (d[s] * (d[s] - 1))
        hist = np.bincount(np.searchsorted(edges[1:-1], z, side="left"), minlength=8) / len(z)
        vals.append(
            np.dot(np.abs(np.cumsum(hist - target[row].astype(float)))[:-1], np.diff(centers))
        )
    return mask, np.mean(vals) if vals else np.nan


class InvalidGraph(ValueError):
    pass


def facts(a):
    if not isinstance(a, np.ndarray) or a.ndim != 2 or len(a) != a.shape[1] or not len(a):
        raise InvalidGraph("shape")
    if a.dtype != np.bool_:
        raise InvalidGraph("binary_storage")
    if np.any(a.diagonal()) or not np.array_equal(a, a.T):
        raise InvalidGraph("simplicity")
    x = a.astype(np.int64)
    t = ((x @ x) * x).sum(1) // 2
    return x.sum(1), t, int(connected_components(a, directed=False, return_labels=False))


class State:
    def __init__(self, a, budget, target):
        self.degree, self.locked_t, _ = facts(a)
        if not np.array_equal(self.degree, budget):
            raise InvalidGraph("bad_stage_A_degree")
        self.target = np.array(target, dtype=np.float64, copy=True)
        if (
            self.target.shape != (4, 8)
            or not np.isfinite(self.target).all()
            or (self.target < 0).any()
        ):
            raise InvalidGraph("bad_target")
        self.mask, self.initial = err(self.degree, self.locked_t, self.target)
        self.graph = a.copy()
        self.graph.setflags(write=False)
        self.error = self.initial
        self.events = []

    def check(self, previous, candidate, rule):
        degree, t, q = facts(candidate)
        if not np.array_equal(degree, self.degree):
            raise InvalidGraph("degree")
        if t.sum() != self.locked_t.sum():
            raise InvalidGraph("triangles")
        _, prior_t, prior_q = facts(previous)
        if q > prior_q or (rule in ("balance", "ranking") and q != prior_q):
            raise InvalidGraph("components")
        if rule in ("ranking", "join") and not np.array_equal(t, prior_t):
            raise InvalidGraph("participation")
        mask, val = err(degree, t, self.target)
        if not np.array_equal(mask, self.mask):
            raise InvalidGraph("support")
        if mask.any() and (not np.isfinite(val) or val > self.error + 1e-12):
            raise InvalidGraph("allocation")
        return val

    def commit(self, stage, operation, rule=None):
        snapshot = self.graph.copy()
        snapshot.setflags(write=False)
        try:
            result = operation(snapshot.copy())
            value = self.check(snapshot, result, rule or stage)
        except (InvalidGraph, AssertionError, FloatingPointError) as exc:
            # Recompute from the private snapshot. Never keep a partly edited graph.
            self.error = self.check(snapshot, snapshot, "ranking")
            self.graph = snapshot
            self.events.append(
                dict(
                    stage=stage,
                    reason=str(exc) or type(exc).__name__,
                    error=float(self.error) if self.mask.any() else None,
                )
            )
            return False
        self.graph = result.copy()
        self.graph.setflags(write=False)
        self.error = value
        return True
