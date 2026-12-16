"""These tests must also pass under python -O."""

import numpy as np
from guard import State, InvalidGraph


def check(v):
    if not v:
        raise RuntimeError("TEST FAILED")


def graph(edges):
    a = np.zeros((6, 6), dtype=bool)
    for u, v in edges:
        a[u, v] = a[v, u] = 1
    return a


c6 = graph([(i, (i + 1) % 6) for i in range(6)])
pair = graph([(0, 1), (1, 2), (2, 0), (3, 4), (4, 5), (5, 3)])
t = np.zeros((4, 8))
t[3, 0] = 1
a = State(c6, c6.sum(1), t)


def bad_call(x):
    x[:] = False
    raise AssertionError("interrupted")


def fail(st, fn, reason):
    before = st.graph.copy()
    val = st.error
    check(not st.commit("test", fn))
    check(np.array_equal(before, st.graph) and np.allclose(st.error, val, equal_nan=True))
    check(st.events[-1]["reason"] == reason)


fail(a, lambda x: pair, "triangles")
fail(a, lambda x: x[:-1], "shape")
fail(a, lambda x: x.astype(float), "binary_storage")
fail(a, lambda x: x | np.eye(6, dtype=bool), "simplicity")
fail(a, lambda x: np.triu(x), "simplicity")
fail(a, lambda x: np.zeros_like(x), "degree")
fail(a, bad_call, "interrupted")
check(a.commit("ranking", lambda x: x[::-1, ::-1]))
b = State(c6, c6.sum(1), np.zeros_like(t))
fail(b, lambda x: pair, "triangles")
check(np.isnan(b.error))
try:
    State(c6, c6.sum(1) + 1, t)
except InvalidGraph:
    pass
else:
    raise RuntimeError("bad initial lock was not rejected")
print(
    "OK: invalid shape, dtype, loop, asymmetry, degrees, triangle drift, assertion, continuation, empty support and bad initial lock. __debug__ =",
    __debug__,
)
