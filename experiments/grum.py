"""Size-matched TU experiments. Local topology adapters to the common graph transformer."""

from diffusion import tm, nn, F, gc
import time
from panel import cells, split, sha, Path, np, torch
import math


def backbone(x, e, y, u, w):
    return tm.GraphTransformer(
        2,
        dict(X=x, E=e, y=y),
        dict(X=32, E=16, y=16),
        dict(dx=32, de=16, dy=16, n_head=4, dim_ffX=64, dim_ffE=32),
        dict(X=u, E=w, y=1),
        nn.ReLU(),
        nn.ReLU(),
    ).cuda()


@torch.no_grad()
def gen(model, m, v):
    S = model.start(m, v)
    j = torch.zeros((), device="cuda", dtype=torch.float32)
    ok = torch.ones((), device="cuda", dtype=torch.bool)

    def tick():
        ok.logical_and_(model.advance(S, m, v, j))
        j.add_(1)

    for _ in range(5):
        tick()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        tick()
    for _ in range(995):
        g.replay()
    assert j.item() == 1000 and bool(ok) and all(torch.isfinite(u).all() for u in S)
    return ((S[0] > 0.5) & v).cpu().numpy()


def run(c, cls):
    d, r, s = c
    p, a, ids = split(*c)
    q = Path("baselines") / p.name
    q.mkdir(parents=True, exist_ok=True)
    path = q / (cls.name + ".npz")
    ck = path.with_suffix(".pt")
    if path.exists() and ck.exists():
        return
    n = max(map(len, a))
    lens = np.array(list(map(len, a)))
    print("start", p, cls.name, n, flush=True)
    torch.manual_seed(s)
    A = torch.tensor(
        np.stack([np.pad(x, ((0, n - len(x)),) * 2) for x in a]), device="cuda", dtype=torch.float
    )
    M = torch.arange(n, device="cuda")[None, :] < torch.tensor(lens, device="cuda")[:, None]
    V = M[:, :, None] & M[:, None, :] & ~torch.eye(n, device="cuda", dtype=torch.bool)
    model = cls(A, M, V)
    net = model.net
    opt = torch.optim.Adam(net.parameters(), lr=0.001, capturable=True, fused=True)
    batches = torch.randint(len(a), (1500, 8), generator=torch.Generator().manual_seed(s + 917))
    B = batches.cuda()
    j = torch.zeros((), device="cuda", dtype=torch.long)
    trace = torch.empty(1500, device="cuda")

    def step():
        i = B.index_select(0, j.view(1))[0]
        opt.zero_grad(set_to_none=True)
        loss = model.loss(A[i], M[i], V[i], i)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        opt.step()
        trace.index_copy_(0, j.view(1), loss.detach().view(1))
        j.add_(1)

    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(6):
        step()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        step()
    for _ in range(1494):
        g.replay()
    torch.cuda.synchronize()
    t1 = time.perf_counter()
    losses = trace.cpu().numpy()
    steps = int(j.item())
    assert steps == 1500 and np.isfinite(losses).all()
    assert {int(v["step"]) for v in opt.state.values()} == {1500}
    assert all(torch.isfinite(x).all() for x in net.parameters())
    net.eval()
    torch.manual_seed(s + 3401)
    masks = M[ids]
    valid = V[ids]
    print("fit", steps, round(t1 - t0, 2), losses[-10:].mean(), flush=True)
    b = np.concatenate(
        [
            gen(model, mm, vv)
            for mm, vv in zip(
                masks.split(64 if n <= 114 else 32), valid.split(64 if n <= 114 else 32)
            )
        ]
    )
    assert np.array_equal(b, b.transpose(0, 2, 1)) and len(b) == 64
    t2 = time.perf_counter()
    torch.save(dict(net=net.state_dict(), optimizer=opt.state_dict(), steps=steps), ck)
    np.savez_compressed(
        path,
        adj=b,
        n=lens[ids],
        manifest=sha(p / "ids.json"),
        batch=batches.numpy(),
        loss=losses,
        optimizer_steps=steps,
        sampling_steps=1000,
        train_seconds=t1 - t0,
        generate_seconds=t2 - t1,
        weights=sha(ck),
    )
    print("done", p, cls.name, round(t2 - t0, 2), flush=True)


def train(cls):
    print(torch.__version__, torch.cuda.get_device_name(), flush=True)
    stream = torch.cuda.Stream()
    with torch.cuda.stream(stream):
        for c in cells:
            run(c, cls)
            gc.collect()
            torch.cuda.empty_cache()


from threadpoolctl import threadpool_limits


def noise(a, v):
    z = torch.randn_like(a).triu(1)
    return (z + z.transpose(1, 2)) * v


def coeff(t, s):
    # OU(1), sigma(0) = s, sigma(1) = s/2
    beta = s * s * t * (1 - 0.375 * t)
    rest = s * s * (1 - t) * (0.625 - 0.375 * t)
    var = s * s * (1 - 0.75 * t)
    return beta, rest, var


def perturb(u, t, s, prior, eps):
    beta, rest, var = coeff(t, s)
    a = torch.sinh(0.5 * beta)
    b = torch.sinh(0.5 * rest)
    c = math.sinh(0.3125 * s * s)
    return (b * prior + a * u) / c + torch.sqrt(2 * a * b / c) * eps


def transition(z, p, t, s, eps, dt):
    beta, rest, var = coeff(t, s)
    drift = var * ((p - torch.exp(-rest * 0.5) * z) / (2 * torch.sinh(0.5 * rest)) - 0.5 * z)
    return z + drift * dt + torch.sqrt(var * dt) * eps


class GruM:
    name = "GruM"

    def __init__(self, A, M, V):
        self.net = backbone(2, 2, 1, 2, 1)
        aux = np.zeros((*A.shape[:2], 2), np.float32)
        with threadpool_limits(limits=1):
            for i, (a, n) in enumerate(zip(A.cpu().numpy(), M.sum(1).cpu().numpy())):
                b = a[:n, :n].astype(float)
                w, U = np.linalg.eigh(np.diag(b.sum(1)) - b)
                u = U[:, w >= 1e-5][:, :2]
                aux[i, :n, : u.shape[1]] = u * 10
        self.aux = torch.from_numpy(aux).cuda()

    def predict(self, x, z, t, m, v):
        inv = z.abs().sum(-1).clamp_min(1).rsqrt()
        second = (z @ (inv[:, :, None] * z * inv[:, None, :])) * v
        out = self.net(x, torch.stack((z, second), -1), t.reshape(-1, 1), m)
        xp = 10 * F.normalize(out.X, dim=1, eps=1e-8) * m[..., None]
        return xp, out.E[..., 0].sigmoid() * v

    def loss(self, a, m, v, i):
        t = 0.998 * torch.rand((8, 1, 1), device="cuda")
        x = self.aux[i]
        xt = perturb(x, t, 0.2, torch.randn_like(x), torch.randn_like(x)) * m[..., None]
        z = perturb(a, t, 0.4, noise(a, v), noise(a, v))
        xp, p = self.predict(xt, z, t, m, v)
        _, rest, var = coeff(t, 0.4)
        l = var.sqrt() / (2 * torch.sinh(0.5 * rest))
        return 0.5 * ((xp - x).square().sum((1, 2)) + 5 * ((p - a) * l).square().sum((1, 2))).mean()

    def start(self, m, v):
        return [noise(v.float(), v), torch.randn((*m.shape, 2), device="cuda") * m[..., None]]

    def advance(self, S, m, v, j):
        z, x = S
        t = (j * (0.998 / 999)).expand(len(m), 1, 1)
        xp, p = self.predict(x, z, t, m, v)
        z.copy_(transition(z, p, t, 0.4, noise(z, v) * (j < 999), 0.001))
        x.copy_(transition(x, xp, t, 0.2, torch.randn_like(x) * (j < 999), 0.001) * m[..., None])
        return torch.isfinite(z).all() & torch.isfinite(x).all()


if __name__ == "__main__":
    train(GruM)
