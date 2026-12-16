"""Degree- and triangle-preserving walks with a learned spectral selector."""

from panel import sets, extra
from repair import cc, participation, verify
import torch, numpy as np
from torch import nn


def pool(a, rng):
    x = a.copy()
    edges = np.argwhere(np.triu(x, 1))
    m = len(edges)
    graphs = [a]
    seen = {a.tobytes()}
    if m < 2:
        return graphs
    comp = cc(x)
    base = participation(a)
    proposals = rng.integers(m, size=(31, 16, 2))
    dirs = rng.integers(2, size=(31, 16))
    for row, bits in zip(proposals, dirs):
        for (e, f), bit in zip(row, bits):
            i, j = edges[e]
            k, l = edges[f]
            if bit:
                k, l = l, k
            if len({i, j, k, l}) < 4 or x[i, k] or x[j, l]:
                continue
            if (x[i] & x[j]).any() or (x[k] & x[l]).any():
                continue
            x[i, j] = x[j, i] = x[k, l] = x[l, k] = False
            if (x[i] & x[k]).any() or (x[j] & x[l]).any():
                x[i, j] = x[j, i] = x[k, l] = x[l, k] = True
                continue
            x[i, k] = x[k, i] = x[j, l] = x[l, j] = True
            if cc(x) != comp:
                x[i, k] = x[k, i] = x[j, l] = x[l, j] = False
                x[i, j] = x[j, i] = x[k, l] = x[l, k] = True
                continue
            edges[e] = i, k
            edges[f] = j, l
        if x.tobytes() not in seen:
            verify(a, x)
            assert np.array_equal(base, participation(x)) and cc(x) == comp
            graphs.append(x.copy())
            seen.add(x.tobytes())
    return graphs


def network(linear):
    if linear:
        return nn.Linear(128, 1, bias=False)
    return nn.Sequential(
        nn.Linear(128, 64), nn.SiLU(), nn.Linear(64, 32), nn.SiLU(), nn.Linear(32, 1, bias=False)
    )


def cdf(a):
    d = a.sum(1)
    s = 1 / np.sqrt(np.maximum(d, 1))
    vals = np.linalg.eigvalsh(np.diag((d > 0).astype(float)) - s[:, None] * a * s[None, :])
    return np.searchsorted(vals, (np.arange(128) + 0.5) / 64) / len(d)


def tensor(pools, target):
    n = np.array([len(g) for g in pools])
    valid = torch.tensor(np.arange(32)[None, :] < n[:, None])
    x = np.zeros((64, 32, 128), np.float32)
    for i, gs in enumerate(pools):
        x[i, : len(gs)] = [(cdf(g) - target) * 50 for g in gs]
    return torch.tensor(x), valid


def decision(net, x, mask):
    with torch.no_grad():
        return net(x).squeeze(-1).masked_fill(~mask, -torch.inf).argmax(1).numpy()


class Residual(nn.Module):
    def __init__(self):
        super().__init__()
        self.skip = network(True)
        self.correction = network(False)

    def forward(self, x):
        return self.skip(x) + self.correction(x)


def choices(c, gs, key):
    d, r, s = c
    return [
        pool(g, np.random.default_rng([(sets + extra).index(d), r, s, key, i]))
        for i, g in enumerate(gs)
    ]


def fit4(xs, seed, lin):
    torch.manual_seed(seed)
    net = network(True) if lin else Residual()

    opt = torch.optim.Adam(net.parameters(), lr=0.001)
    g = torch.Generator().manual_seed(seed + 775)
    parts = []
    for x, mask in xs:
        base = x.sum(1) / mask.sum(1, keepdim=True)
        parts.append((x, mask, base, base.mean(0)))
    batches = []
    trace = []
    for step in range(1500):
        x, mask, base, mu = parts[step % 4]
        ids = torch.randint(64, (8,), generator=g)
        batches.append(ids)
        b = x[ids]
        w = net(b).squeeze(-1).masked_fill(~mask[ids], -torch.inf).softmax(1)
        delta = (b * w[:, :, None]).sum(1) - base[ids]
        objective = (mu + delta.mean(0)).square().mean()
        opt.zero_grad(set_to_none=True)
        objective.backward()
        opt.step()
        trace.append(float(objective.detach()))
    assert np.isfinite(trace).all() and {int(v["step"]) for v in opt.state.values()} == {1500}
    return dict(
        net=net.state_dict(), trace=trace, batches=torch.stack(batches), optimizer=opt.state_dict()
    )
