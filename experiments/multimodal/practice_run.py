"""Use the unchanged image-goal tests with optional goal slot differences."""

from __future__ import annotations

import argparse
from pathlib import Path
from types import SimpleNamespace

import torch

from fiber.multimodal import Signal, load_checkpoint

from . import audit, goal_plans, practice_lock, protocol, robot_data, tables, train
from . import goal_run as gr
from .download import digest
from .robot_data import ensure

NAMES = (protocol.PRIMARY, *practice_lock.RUNS)


class PairedGoal(goal_plans.ImageGoal):
    """The direct inverse query can attend to corresponding changes in the goal slots."""

    @torch.inference_mode()
    def plan(self, current, goal, axes):
        x, y = (
            torch.from_numpy(goal_plans.frame(view)).to(self.device) for view in (current, goal)
        )
        scene = self.model.observe({"rgb": Signal.now(x)})
        desired = self.model.observe({"rgb": Signal.now(y)})
        target = self.model.encoder.embed(desired)

        def predict(memory, requests, *, cue):
            ensure(cue is target, "Different goal")
            return self.model.inverse(memory, desired, requests)

        queries = SimpleNamespace(
            predict=predict, candidates=self.model.candidates, target=self.model.target
        )
        return goal_plans.choose(queries, scene, target, axes, self.method).cpu().numpy()


def extra(name):
    ensure(name in NAMES, "Unknown fit")
    if name == protocol.PRIMARY:
        return {}
    return dict(
        practice_runner=digest(Path(__file__)),
        slot_differences=practice_lock.RUNS[name] in ("slots", "short"),
    )


def run(a):
    import cv2

    from fiber.data import Archive
    from fiber.evaluate import save_result

    cv2.setNumThreads(1)
    device = torch.device(a.device)
    train.setup(device, 0)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    name = a.model.stem
    spec = extra(name)
    expected = tables.identity(name) if a.split == "test" or name == protocol.PRIMARY else a.sha256
    if a.split == "test":
        ensure(practice_lock.LOCK.exists() and a.n == 64, "Register every fit before testing")
    ensure(0 < a.n <= 64 and (a.sha256 is None or a.sha256 == expected), "Invalid evaluation")
    bundle = load_checkpoint(a.model, device=device, sha256=expected)
    if name != protocol.PRIMARY:
        ensure(bundle.info["practice"]["mode"] == practice_lock.RUNS[name], "Different training")
    policy_type = PairedGoal if spec.get("slot_differences") else goal_plans.ImageGoal
    for task in a.tasks:
        with Archive(task) as db:
            indices = gr.rows(db, a.split)[: a.n]
            for method in a.methods:
                config = {**gr.meta(bundle, name, task, method, a.split, a.n), **spec}
                target = a.out / name / a.split / (task + "_" + method + ".json")
                if not target.exists():
                    ensure(not a.verify, "Missing trajectories")
                    traces = gr.collect(policy_type(bundle.model, method), db, indices)
                    save_result(target, dict(config=config, records=traces))
                log = audit.record(target)
                ensure(log["config"] == config, "Different evaluation recipe")
                gr.replay(db, indices, log["records"])
                times = [r["first_hit"] for r in log["records"]]
                hits = {str(t): sum(0 < x <= t for x in times) for t in (8, 15, 25, 50)}
                receipt = dict(sha256=digest(target), hits=hits)
                proof = target.with_suffix(".verified.json")
                if not a.verify and not proof.exists():
                    save_result(proof, receipt)
                ensure(receipt == audit.record(proof), "Changed receipt")
                print(task, name, a.split, method, len(times), hits, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("model", type=Path)
    p.add_argument("--sha256")
    p.add_argument("--tasks", nargs="+", choices=robot_data.DOMAINS, default=robot_data.DOMAINS)
    p.add_argument("--methods", nargs="+", choices=goal_plans.METHODS, default=goal_plans.METHODS)
    p.add_argument("--n", type=int, default=64)
    p.add_argument("--split", choices=("dev", "test"), default="dev")
    p.add_argument("--device", default="cpu")
    p.add_argument("--out", type=Path, default=gr.DEST)
    p.add_argument("--verify", action="store_true")
    run(p.parse_args())
