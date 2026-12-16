import time
from panel import cells, split, sha, np, torch, sys

sys.path[:0] = ["GDSS", "DiGress"]
import types, gc
import torch.nn as nn
from torch.nn import functional as F
from models.ScoreNetwork_A import ScoreNetworkA
from models.ScoreNetwork_X import ScoreNetworkX
from sde import VPSDE, VESDE
import solver, losses

solver.trange = lambda a, b, **kw: range(a, b)


class PlaceHolder:
    def __init__(self, X, E, y):
        self.X, self.E, self.y = X, E, y

    def mask(self, node_mask):
        self.X = self.X * node_mask[..., None]
        self.E = self.E * (node_mask[:, :, None] & node_mask[:, None, :])[..., None]
        return self


sys.modules["src.utils"] = types.SimpleNamespace(PlaceHolder=PlaceHolder)
sys.modules["src.diffusion.diffusion_utils"] = types.SimpleNamespace(
    assert_correctly_masked=lambda *args: None
)
import src.models.transformer_model as tm

tm.masked_softmax = lambda x, mask, **kw: torch.softmax(
    x.masked_fill((mask == 0).unsqueeze(-1), -torch.inf), **kw
)


# Allocate the diagonal mask on-device for CUDA graph capture.
class DeviceOps:
    def __getattr__(self, k):
        return getattr(torch, k)

    def eye(self, n):
        return torch.eye(n, device="cuda")


tm.torch = DeviceOps()


def run(d, r, s, name, steps=1500):
    p, a, idx = split(d, r, s)
    assert steps == 1500
    label = name
    dest = p / (label + ".npz")
    if dest.exists() and (p / (label + ".pt")).exists():
        return
    st = time.time()
    torch.manual_seed(s)
    n = max(map(len, a))
    device = "cuda"
    print(time.ctime(), p, name, n)
    A = torch.tensor(
        np.stack([np.pad(x, ((0, n - len(x)),) * 2) for x in a]), device=device, dtype=torch.float
    )
    M = (
        torch.arange(n, device=device)[None, :]
        < torch.tensor(list(map(len, a)), device=device)[:, None]
    )
    V = M[:, :, None] & M[:, None, :] & ~torch.eye(n, device=device, dtype=torch.bool)
    sizes = M[idx]
    valid = V[idx]
    if name == "GDSS":
        net = nn.ModuleList(
            [ScoreNetworkX(1, 2, 16), ScoreNetworkA(1, n, 16, 2, 2, 2, 2, 2, 16)]
        ).cuda()
        vx, va = VPSDE(0.1, 10, 200), VESDE(0.01, 1, 200)
        obj = losses.get_sde_loss_fn(vx, va, reduce_mean=True)

        def loss(i):
            losses.node_flags = lambda _: M[i].float()
            return sum(obj(*net, M[i].float().unsqueeze(-1), A[i]))

        def generate():
            def bounded(m, inputs):
                x, y, f = inputs
                return x.clamp(-5, 5), y.clamp(-3, 3), f

            for m in net:
                m.register_forward_pre_hook(bounded)
            sampler = solver.get_pc_sampler(vx, va, (64, n, 1), (64, n, n), continuous=True)
            z = sampler(*net, sizes.float())[1]
            assert torch.isfinite(z).all()
            return (z + z.transpose(1, 2) > 0.99999999) & valid
    else:
        net = tm.GraphTransformer(
            2,
            dict(X=1, E=2, y=1),
            dict(X=32, E=16, y=16),
            dict(dx=32, de=16, dy=16, n_head=4, dim_ffX=64, dim_ffE=32),
            dict(X=1, E=2, y=1),
            nn.ReLU(),
            nn.ReLU(),
        ).cuda()
        pi = A.sum() / V.sum()
        T = 100
        bar = (
            torch.cos((torch.arange(T + 1, device=device) / T + 0.008) / 1.008 * torch.pi / 2) ** 2
        )
        bar = bar / bar[0].clone()

        def flip(pr, v):
            e = (torch.rand_like(pr) < pr).triu(1)
            return (e | e.transpose(1, 2)).float() * v

        def predict(e, m, v, t):
            E = torch.stack((1 - e, e), -1) * v[..., None]
            return net(m.float()[..., None], E, t.float().reshape(-1, 1) / T, m).E

        def loss(i):
            t = torch.randint(1, T + 1, (8,), device=device)
            e = flip(pi + (A[i] - pi) * bar[t, None, None], V[i])
            logits = predict(e, M[i], V[i], t)
            return (
                F.cross_entropy(logits.permute(0, 3, 1, 2), A[i].long(), reduction="none") * V[i]
            ).sum() / V[i].sum()

        def generate():
            z = flip(torch.ones_like(valid, dtype=torch.float) * pi, valid)
            for k in range(T, 0, -1):
                q = predict(z, sizes, valid, torch.full((64,), k, device=device)).softmax(-1)[
                    ..., 1
                ]
                alpha = bar[k] / bar[k - 1]

                def post(b):
                    u = pi + bar[k - 1] * (b - pi)
                    a = pi * (1 - alpha) + alpha
                    l1 = z * a + (1 - z) * (1 - a)
                    l0 = z * (a - alpha) + (1 - z) * (1 - a + alpha)
                    return u * l1 / (u * l1 + (1 - u) * l0).clamp_min(1e-12)

                prob = q * post(1) + (1 - q) * post(0)
                z = flip(prob, valid)
            assert torch.isfinite(prob).all()
            return z.bool()

    opt = torch.optim.Adam(net.parameters(), lr=0.001, capturable=True, fused=True)

    def step():
        opt.zero_grad(set_to_none=True)
        val = loss(torch.randint(len(a), (8,), device=device))
        val.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        opt.step()
        return val.detach()

    for j in range(6):
        v = step()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        v = step()
    trace = []
    for j in range(6, steps):
        g.replay()
        if j % 100 == 99 or j == steps - 1:
            trace.append(v.item())
    assert np.isfinite(trace).all()
    assert next(iter(opt.state.values()))["step"].item() == steps
    print("trained", time.time() - st, trace)
    net.eval()
    with torch.no_grad():
        b = generate().cpu().numpy()
    assert np.array_equal(b, b.transpose(0, 2, 1))
    np.savez_compressed(
        dest,
        adj=b,
        loss=trace,
        steps=steps,
        optimizer_steps=int(next(iter(opt.state.values()))["step"].item()),
        manifest=sha(p / "ids.json"),
    )
    torch.save(net.state_dict(), p / (label + ".pt"))
    print("done", time.time() - st, b.sum() / 128)


if __name__ == "__main__":
    print(torch.__version__, torch.cuda.get_device_name())
    stream = torch.cuda.Stream()
    with torch.cuda.stream(stream):
        for cell in cells:
            for method in ["DiGress", "GDSS"]:
                run(*cell, method, 1500)

                gc.collect()
                torch.cuda.empty_cache()
