import time
from panel import CORE, folder, records, sha, cells, os, sys, json, torch, np
from topogenfound.scope.trainer import (
    SCOPEDecoderTrainer,
    SCOPETrainingConfig,
    load_scope_checkpoint,
)
from topogenfound.scope.decoder import SCOPEConfig, ProjectionConfig, HardProjectionConfig
from topogenfound.scope.protocol import SCOPEMechanismProtocol
from topogenfound.scope.checkpointing import PeriodicCheckpointConfig, PeriodicCheckpointManager
from topogenfound.scope.objective import SCOPELossWeights
from dataclasses import asdict
import traceback, concurrent.futures, psutil

yamlfile = CORE / ("configs/scope_target_only_v2416_elementwise_projection_clip.yaml")
cfg = SCOPEMechanismProtocol.from_yaml(yamlfile)


def config(d, s):
    z = cfg
    proj = ProjectionConfig(
        **{
            k: getattr(z, "projection_" + k)
            for k in asdict(ProjectionConfig())
            if hasattr(z, "projection_" + k)
        }
    )
    hard = HardProjectionConfig(
        mode=z.hard_realization_mode,
        threshold=z.strict_threshold,
        triangle_swap_rounds=z.hard_triangle_swap_rounds,
        triangle_candidate_edges=z.hard_triangle_candidate_edges,
        local_closure_swap_rounds=z.hard_local_closure_swap_rounds,
        local_closure_candidate_edges=z.hard_local_closure_candidate_edges,
        swap_rounds=z.hard_affinity_swap_rounds,
        swap_candidate_edges=z.hard_affinity_candidate_edges,
    )
    model = SCOPEConfig(
        max_nodes=z.max_nodes,
        projection_input_gauge=z.projection_input_gauge,
        projection_input_max_abs=z.projection_input_max_abs,
        projection_input_conditioning=z.projection_input_conditioning,
        projection=proj,
        hard_projection=hard,
    )
    c = SCOPETrainingConfig(
        target_dataset=d,
        optimizer_steps=z.optimizer_steps,
        batch_size=z.batch_size,
        learning_rate=z.learning_rate,
        seed=s,
        model=model,
        training_local_closure_redistribution=z.training_local_closure_redistribution == "enabled",
        distributional_intervention_gradient_mode=z.distributional_intervention_gradient_mode,
        loss=SCOPELossWeights(
            local_closure=z.local_closure_loss_weight,
            local_closure_intervention=z.local_closure_intervention_weight,
        ),
    )
    assert (
        c.optimizer_steps,
        c.batch_size,
        c.learning_rate,
        model.max_nodes,
        hard.local_closure_swap_rounds,
        hard.local_closure_candidate_edges,
    ) == (1500, 8, 0.001, 186, 32, 64)
    return c


class Progress(PeriodicCheckpointManager):
    def should_checkpoint(self, step):
        if step == 1 or step % 10 == 0:
            tmp = self.directory / "progress.tmp"
            tmp.write_text(
                json.dumps(
                    dict(
                        step=step,
                        pid=os.getpid(),
                        time=time.time(),
                        rss_MB=psutil.Process().memory_info().rss // 1000000,
                    )
                )
            )
            os.replace(tmp, self.directory / "progress.json")
        return super().should_checkpoint(step)


def trainer(d, r, s):
    p = folder((d, r, s))
    conf = config(d, s)
    return SCOPEDecoderTrainer(
        conf,
        checkpoint_path=p / "ck1500.pt",
        device="cpu",
        periodic_checkpoint_manager=Progress(
            p, config=PeriodicCheckpointConfig(enabled=True, interval_steps=100)
        ),
    )


def restore(t, p):
    state = load_scope_checkpoint(p / "ck1500.pt", map_location="cpu")
    assert state["optimizer_step"] == len(state["trace"]) == 1500 and {
        int(v["step"]) for v in state["optimizer_state"]["state"].values()
    } == {1500}
    assert len(state["batch_sequence"]) == 12000
    torch.nn.ModuleDict({"decoder": t.model, "posterior": t.posterior}).load_state_dict(
        state["model_state"]
    )
    t.model.eval()
    t.posterior.eval()
    return state


def pad_hook(module, args):
    plan, z, counts, noise = args
    assert noise.shape[1] == 186
    # Reuse the original full random draw and omit only columns beyond ALL graph sizes.
    return (plan, z, counts, noise[:, : int(counts.max()), :])


def run(cell):
    d, r, s = cell
    p = folder(cell)
    if (p / "trained.json").exists():
        record = json.loads((p / "trained.json").read_text())
        return (
            record["checkpoint"] == sha(p / "ck1500.pt")
            and record["ids"] == sha(p / "ids.json")
            and record["yaml"] == sha(yamlfile)
        )
    print(time.ctime(), cell, "start", os.getpid(), flush=True)
    try:
        _, rec, _ = records(*cell)
        t = trainer(*cell)
        conf = asdict(t.config)
        (p / "config.json").write_text(json.dumps(conf, indent=2))
        existing = sorted(p.glob("checkpoint_step_*.pt"))
        resume = existing[-1] if existing else None
        if not (p / "ck1500.pt").exists():
            hook = t.model.register_forward_pre_hook(pad_hook)
            try:
                t.fit(rec, role="fewshot_train", resume_from=resume)
            finally:
                hook.remove()
        st = restore(t, p)
        assert np.isfinite([row["total"] for row in st["trace"]]).all()
        (p / "trained.json").write_text(
            json.dumps(
                dict(
                    steps=1500,
                    checkpoint=sha(p / "ck1500.pt"),
                    yaml=sha(yamlfile),
                    ids=sha(p / "ids.json"),
                    loss=st["trace"][-1]["total"],
                    finished=time.time(),
                )
            )
        )
        print(time.ctime(), cell, "verified", flush=True)
        return True
    except Exception:
        err = traceback.format_exc()
        (p / "training_failure.txt").write_text(err)
        print(time.ctime(), cell, err, flush=True)
        return False


if __name__ == "__main__":
    print("Protocol", asdict(config("PTC_FR", 42)), flush=True)
    with concurrent.futures.ProcessPoolExecutor(
        int(sys.argv[1]) if len(sys.argv) > 1 else 10
    ) as ex:
        result = list(ex.map(run, cells))
    print("completed", sum(result), len(cells))
    assert all(result)
