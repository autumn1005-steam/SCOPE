"""Run SCOPE from an existing base checkpoint, or fit its ranking heads first."""

from panel import sets, extra, records, folder, sha, split
from train import trainer, restore
from guard import InvalidGraph
from ranking import choices, pool, tensor, fit4, cdf, Residual, decision
from repair import decode_one, require, challenge, cc, template
from threadpoolctl import threadpool_limits
from pathlib import Path
from functools import lru_cache
import argparse, random, zipfile, os, json
import torch, numpy as np
from topogenfound.scope.trainer import (
    compute_topology_plan_v4,
    batch_local_closure_controls,
    local_closure_control_from_adjacency,
    target_transitivity_from_plan,
    batch_distributional_local_closure_controls,
    distributional_local_closure_control_from_adjacency,
)


def writefile(dest, **kw):
    tmp = dest.with_suffix(".partial")
    with tmp.open("wb") as f:
        np.savez_compressed(f, **kw)
    os.replace(tmp, dest)


@lru_cache(None)
def corpus(name):
    with zipfile.ZipFile(name + ".zip") as z:

        def load(k):
            return (
                np.loadtxt(z.open(name + "/" + name + "_" + k + ".txt"), dtype=int, delimiter=",")
                - 1
            )

        ix = load("graph_indicator")
        ed = load("A")
    assert (ix[ed[:, 0]] == ix[ed[:, 1]]).all()
    counts = np.bincount(ix)
    start = counts.cumsum() - counts
    assert np.array_equal(ix, np.repeat(np.arange(len(counts)), counts))
    arr = [np.zeros((n, n), bool) for n in counts]
    for i, j in ed:
        if i == j:
            continue
        k = ix[i]
        u = i - start[k]
        v = j - start[k]
        arr[k][u, v] = arr[k][v, u] = 1
    return arr


def metadata(c):
    d, r, s = c
    arr = corpus(d)
    N = len(arr)
    ids = list(range(N))
    random.Random(s).shuffle(ids)
    cutoff = int(0.8 * N)
    visible = random.Random(s).sample(ids[:cutoff], int(np.ceil(r * cutoff / 100)))
    chosen = torch.randint(
        len(visible), (64,), generator=torch.Generator().manual_seed(s + 509)
    ).tolist()
    return dict(
        dataset=d,
        ratio=r,
        seed=s,
        train=visible,
        sample=[visible[k] for k in chosen],
        test=ids[cutoff + int(0.1 * N) :],
        validation=ids[cutoff : cutoff + int(0.1 * N)],
        hash=sha(d + ".zip"),
        frozen_source="MSRC_21C",
    )


def ranker_path(c):
    return folder(c) / "selector.pt"


def fit_selector(c, graphs):
    p, train, _ = split(*c)
    target = np.mean([cdf(a) for a in train], axis=0)
    xs = [tensor(choices(c, graphs, k), target) for k in range(5100, 5104)]
    res = fit4(xs, c[2], False)
    lin = fit4(xs, c[2], True)
    require(torch.equal(res["batches"], lin["batches"]), "ranker batches differ")
    path = ranker_path(c)
    torch.save(
        dict(
            res=res,
            linear=lin,
            target=torch.from_numpy(target),
            manifest=sha(p / "ids.json"),
            base=sha(p / "ck1500.pt"),
        ),
        path.with_suffix(".tmp"),
    )
    os.replace(path.with_suffix(".tmp"), path)


def frozen(c):
    p = folder(c)
    st = torch.load(ranker_path(c), map_location="cpu", weights_only=True)
    require(
        st["manifest"] == sha(p / "ids.json") and st["base"] == sha(p / "ck1500.pt"),
        "selector input mismatch",
    )
    net = Residual()
    net.load_state_dict(st["res"]["net"])
    return st["target"].numpy(), net.eval()


@torch.inference_mode()
def generate(c, offset, output, audit=False):
    d, r, s = c
    is_ext = d in extra
    if output.exists():
        raise FileExistsError(output)
    if offset < 0 or (is_ext and offset):
        raise ValueError("external transfer uses offset 0")
    src = ("MSRC_21C", r, s) if is_ext else c
    p = folder(src)
    require(
        sha(p / "ck1500.pt") == json.loads((p / "trained.json").read_text())["checkpoint"],
        "checkpoint mismatch",
    )
    model = trainer(*src)
    fit_state = restore(model, p)
    require(fit_state["optimizer_step"] == 1500, "incorrect training budget")
    if is_ext:
        m = metadata(c)
        idx = m["sample"]
        sub = [torch.tensor(corpus(d)[j], dtype=torch.float32) for j in idx]
    else:
        _, rec, _ = records(*c)
        idx = torch.randint(
            len(rec), (64,), generator=torch.Generator().manual_seed(s + 509 + offset)
        ).tolist()
        sub = [rec[j].adjacency for j in idx]
    selector = ranker_path(src)
    if not selector.exists() and (is_ext or offset):
        raise FileNotFoundError("Run the original cell with offset 0 before transfer or new draws.")
    ref = template(c)
    projected = []
    plans = torch.stack([compute_topology_plan_v4(x).values[0] for x in sub]).float()
    noise = torch.randn((64, 186, 16), generator=torch.Generator().manual_seed(s + 3077 + offset))
    states = []
    logs = []
    initial = []
    sources = []
    for i in range(0, 64, 8):
        u = sub[i : i + 8]
        plan = plans[i : i + 8]
        z = model.posterior(plan)[0]
        local = batch_local_closure_controls(
            [local_closure_control_from_adjacency(x) for x in u],
            target_transitivity=target_transitivity_from_plan(plan),
            dtype=plan.dtype,
            device="cpu",
        )
        dist = batch_distributional_local_closure_controls(
            [distributional_local_closure_control_from_adjacency(x) for x in u],
            dtype=plan.dtype,
            device="cpu",
        )
        out = model.model(
            plan,
            z,
            torch.tensor(list(map(len, u))),
            noise[i : i + 8],
            local,
            dist,
            apply_local_closure_redistribution=False,
        )
        require(out.projection.max_degree_residual.max() <= 0.002, "projection violation")
        for j, graph in enumerate(u):
            n = len(graph)
            a = out.hard_adjacency[j, :n, :n].numpy().astype(bool)
            degree = out.hard_projection.integer_degrees[j, :n].numpy()
            count = round(n * float(plan[j, 14]))
            prob = out.probabilities[j, :n, :n].numpy().astype(float)
            tar = dist.target_histogram[j].numpy().astype(float)
            projected.append(prob)
            st = decode_one(a, degree, tar, prob, count, ref, i + j, audit, logs)
            states.append(st)
            initial.append(a)
            sources.append(count)
    key = 5203 if is_ext else 5201 if offset == 0 else 5202 if offset == 100000 else offset + 7202
    gs = [st.graph.copy() for st in states]
    if not selector.exists():
        with torch.inference_mode(False):
            fit_selector(c, gs)
    target, net = frozen(src)
    try:
        pools = choices(c, gs, key)
    except (InvalidGraph, AssertionError, FloatingPointError):
        # Only a failing pool is replaced by its verified singleton.
        pools = []
        for i, st in enumerate(states):
            try:
                pools.append(
                    pool(
                        st.graph.copy(),
                        np.random.default_rng([(sets + extra).index(d), r, s, key, i]),
                    )
                )
            except (InvalidGraph, AssertionError, FloatingPointError):
                st.events.append(dict(stage="pool", reason="invalid_candidate"))
                pools.append([st.graph.copy()])
    x, mask = tensor(pools, target)
    ids = decision(net, x, mask)
    if c == ("MSRC_21C", 10, 42) and offset == 0:
        draw = 16
        writefile(
            p / "example.npz",
            P=projected[draw],
            A=initial[draw],
            B=gs[draw],
            graphs=np.stack(pools[draw]),
            ref=target,
            cdfs=np.stack([cdf(g) for g in pools[draw]]),
            scores=net(x[draw, : len(pools[draw])]).flatten().numpy(),
        )
    rows = []
    events = []
    for i, st in enumerate(states):
        if audit:
            challenge(st, "ranking", i, logs)
        selected = st.commit("ranking", lambda x: pools[i][ids[i]])
        if not selected:
            ids[i] = -1
        st.check(st.graph, st.graph, "ranking")
        rows.append(
            [
                len(st.graph),
                sources[i],
                cc(initial[i]),
                cc(st.graph),
                int(st.mask.sum()),
                st.initial,
                st.error,
            ]
        )
        events.extend(dict(draw=i, **e) for e in st.events)
    pad = lambda gs: np.stack([np.pad(g, ((0, 186 - len(g)),) * 2) for g in gs])
    output.parent.mkdir(exist_ok=True, parents=True)
    writefile(
        output,
        manifest=sha(p / "ids.json"),
        offset=offset,
        cell=json.dumps(c),
        adj=pad([st.graph for st in states]),
        initial=pad(initial),
        support=np.stack([st.mask for st in states]),
        hist=np.stack([st.target for st in states]),
        details=np.array(rows),
        columns=[
            "n",
            "source_components",
            "initial_components",
            "final_components",
            "supported",
            "before",
            "after",
        ],
        sample_indices=idx,
        choice=ids,
        events=json.dumps(events, allow_nan=False),
        challenges=json.dumps(logs, allow_nan=False),
    )


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("dataset", choices=sets + extra)
    ap.add_argument("ratio", type=int, choices=[10, 25])
    ap.add_argument("seed", type=int, choices=[42, 43, 44])
    ap.add_argument("output", type=Path)
    ap.add_argument("--offset", type=int, default=0)
    ap.add_argument("--audit", action="store_true")
    a = ap.parse_args()
    with threadpool_limits(limits=1):
        generate((a.dataset, a.ratio, a.seed), a.offset, a.output, a.audit)
