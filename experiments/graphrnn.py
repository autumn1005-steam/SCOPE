"""GraphRNN-S, local size-controlled adaptation. No validation or test topology access."""

import time
from panel import cells, folder, split, sha, Path, np, torch
from torch import nn
import torch.nn.functional as F


class Rows(nn.Module):
    def __init__(self, w):
        super().__init__()
        self.encoder = nn.Sequential(nn.Linear(w, 64), nn.ReLU())
        self.gru = nn.GRU(64, 128, 2, batch_first=True)
        self.out = nn.Sequential(nn.Linear(128, 64), nn.ReLU(), nn.Linear(64, w))

    def forward(self, x, h=None):
        y, h = self.gru(self.encoder(x), h)
        return self.out(y), h


def bfs(A, gen):
    n = len(A)
    perm = gen.permutation(n)
    a = A[np.ix_(perm, perm)]
    seen = np.zeros(n, bool)
    order = []
    for r in range(n):
        if seen[r]:
            continue
        seen[r] = True
        q = [r]
        for u in q:
            v = np.flatnonzero(a[u] & ~seen)
            seen[v] = True
            q.extend(v)
        order.extend(q)
    return a[np.ix_(order, order)]


def run(c):
    d, r, s = c
    root = Path("baselines") / folder(c).name
    root.mkdir(parents=True, exist_ok=True)
    target = root / "GraphRNN-S.npz"
    if target.exists():
        return
    p, train, ids = split(*c)
    t0 = time.perf_counter()
    lens = np.array(list(map(len, train)))
    n = int(lens.max())
    w = n - 1
    torch.manual_seed(s)
    gen = np.random.default_rng(s + 2251)
    batch = gen.integers(len(train), size=(1500, 8))
    net = Rows(w).cuda()
    opt = torch.optim.Adam(net.parameters(), lr=0.001, foreach=True)
    trace = []
    step = 0
    ir, jr = np.tril_indices(n, -1)
    mask = torch.arange(w, device="cuda")[None, :] <= torch.arange(w, device="cuda")[:, None]
    for chunk in range(0, 1500, 50):
        ii = batch[chunk : chunk + 50]
        a = np.zeros((400, w, w), dtype=np.uint8)
        for j, i in enumerate(ii.ravel()):
            g = bfs(train[i], gen)
            m = len(g)
            l = m * (m - 1) // 2
            rows, cols = ir[:l], jr[:l]
            a[j, rows - 1, rows - 1 - cols] = g[rows, cols]
        y = torch.from_numpy(a).to("cuda", dtype=torch.float32).view(50, 8, w, w)
        valid = (
            torch.arange(w, device="cuda")[None, None, :, None]
            < torch.tensor(lens[ii] - 1, device="cuda")[:, :, None, None]
        ) & mask
        for j in range(50):
            opt.zero_grad(set_to_none=True)
            x = torch.cat([torch.ones_like(y[j, :, :1]), y[j, :, :-1]], dim=1)
            logits, _ = net(x)
            loss = (
                F.binary_cross_entropy_with_logits(logits, y[j], reduction="none") * valid[j]
            ).sum() / valid[j].sum()
            loss.backward()
            opt.step()
            trace.append(loss.detach())
            step += 1
    losses = torch.stack(trace).cpu().numpy()
    assert (
        step == 1500
        and np.isfinite(losses).all()
        and {int(a["step"]) for a in opt.state.values()} == {1500}
    )
    t1 = time.perf_counter()
    net.eval()
    with torch.no_grad():
        torch.manual_seed(s + 9301)
        x = torch.ones((64, 1, w), device="cuda")
        h = None
        sizes = torch.tensor(lens[ids], device="cuda")
        adj = torch.zeros((64, 186, 186), dtype=torch.bool, device="cuda")
        for v in range(1, n):
            y, h = net(x, h)
            x = (
                torch.bernoulli(torch.sigmoid(y))
                * mask[v - 1][None, None, :]
                * (sizes > v)[:, None, None]
            )
            adj[:, v, :v] = x[:, 0, :v].flip(1).bool()
        arr = (adj | adj.transpose(1, 2)).cpu().numpy()
    t2 = time.perf_counter()
    torch.save(
        dict(net=net.state_dict(), optimizer=opt.state_dict(), width=w, steps=step),
        root / "weights.pt",
    )
    np.savez_compressed(
        target,
        adj=arr,
        optimizer_steps=step,
        manifest=sha(p / "ids.json"),
        batch=batch,
        loss=losses,
        n=lens[ids],
        train_time=t1 - t0,
        gen_time=t2 - t1,
    )
    print(
        c,
        "steps",
        step,
        "n",
        n,
        "loss",
        losses[-50:].mean(),
        "edges",
        arr.sum() / 128,
        "seconds",
        round(t2 - t0, 2),
        flush=True,
    )


if __name__ == "__main__":
    print(torch.cuda.get_device_name(), flush=True)
    for c in cells:
        run(c)
    print("COMPLETE", flush=True)
