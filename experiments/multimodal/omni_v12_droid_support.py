"""Paired reference policy diagnostics with identical recording, query and distractor choices."""

from pathlib import Path

import numpy as np
import torch

from . import omni_v12_droid_prefix as pv
from . import omni_v12_droid_transport as mt
from .omni_v12_cache import file_digest, save_json
from .omni_v12_cycle import ROOT, read

D = ROOT / "droid"
C = Path("scratch/v12_droid/prefix16")


def assign(x, ix, kind):
    index = np.stack([mt.references(x.numpy(), int(t)) for t in ix.flatten()])
    if kind == "fixed":
        index = np.tile(np.arange(0, 16, 4), (ix.numel(), 1))
    if kind == "common":
        index = np.stack([mt.references(x.numpy(), int(t)) for t in ix.amin(1).repeat_interleave(6)])
    if kind == "excluded":
        # Exclude any past calibration blocks overlapping an option in this question.
        ids = ix.repeat_interleave(6, 0).numpy()
        for row in range(len(index)):
            start = int(ix.flatten()[row])
            blocked = np.abs(index[row, :, None] - ids[row][None, :]).min(1) < 4
            if blocked.any():
                candidates = np.arange(0, start - 19, 2)
                candidates = candidates[np.abs(candidates[:, None] - ids[row][None, :]).min(1) >= 4]
                assert len(candidates)
                order = np.argsort(-np.linalg.norm(x.numpy()[candidates, :3], axis=1))
                candidates = candidates[order]
                for j in np.where(blocked)[0]:
                    free = candidates[~np.isin(candidates, index[row])]
                    index[row, j] = free[0] if len(free) else candidates[0]
    assert (index + 4 <= ix.flatten().numpy()[:, None] - 16).all()
    return torch.from_numpy(index)


@torch.inference_mode()
def run():
    torch.set_num_threads(1)
    plan = read(D / "prefix16/plan.json")
    assert plan["source"] == file_digest(Path(pv.__file__))
    prev = read(D / "prefix16/episodes.json")
    out = D / "reference_support"
    out.mkdir(exist_ok=True, parents=True)
    settings = dict(
        source=file_digest(Path(__file__)),
        matched=file_digest(D / "prefix16/plan.json"),
        features=[file_digest(C / f"{k}.npz") for k in range(16)],
        arms=["fixed", "common", "rolling", "excluded"],
        method="Use only reference transitions ending at least 16 steps before each query. Original questions. No refitting.",
    )
    if (out / "plan.json").exists():
        assert settings == read(out / "plan.json")
    save_json(out / "plan.json", settings)
    models = []
    for seed in plan["seed_ids"]:
        path = D / f"reflected_fixed_s{seed}" / "transport.pt"
        assert file_digest(path) == plan["weights"][f"{seed}_transport"]
        m = mt.MotionJEPA(True)
        m.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
        models.append(m.eval())
    summary = []
    for k, episode in enumerate(plan["recordings"]):
        with np.load(C / f"{k}.npz") as f:
            x = torch.from_numpy(f["x"])
            v = torch.from_numpy(f["v"])
        ix = torch.tensor(episode["indices"])
        ids = ix.flatten()
        candidates = x[ix].repeat_interleave(6, 0)
        expected = torch.arange(len(ids)) % 6
        result = {}
        for kind in settings["arms"]:
            refs = assign(x, ix, kind)
            overlap = (refs[:, :, None] - ix.repeat_interleave(6, 0)[:, None]).abs().amin((1, 2)) < 4
            if kind != "rolling":
                assert not overlap.any()
            a = x[refs, :3]
            eig = torch.linalg.eigvalsh(a.transpose(1, 2) @ a).clamp_min(0)
            rank = (eig / (eig + 0.16)).sum(1)
            wins = []
            reversed_scores = []
            for seed, m in zip(plan["seed_ids"], models, strict=True):
                z = m.embed(v[ids])
                scores = []
                for signal in [v[refs], v[refs].roll(1, 1)]:
                    pred = m.predict(candidates, v[ids - 4], x[refs], signal)
                    scores.append((pred * z[:, None]).sum(-1).argmax(1))
                wins.append(int((scores[0] == expected).sum()))
                reversed_scores.append(int((scores[1] == expected).sum()))
                if kind == "fixed":
                    assert scores[0].tolist() == prev[k][f"{seed}_transport"]["normal"]["choices"]
            result[kind] = dict(
                wins=wins,
                permuted=reversed_scores,
                overlapping=int(overlap.sum()),
                regularized_rank=float(rank.mean()),
                weak_axis=float(eig[:, 0].median()),
            )
        summary.append(result)
    save_json(out / "results.json", summary)
    for key in settings["arms"]:
        print(
            key,
            {
                k: round(
                    float(np.mean([x[key][k] for x in summary]))
                    * (100 / 72 if k in ["wins", "permuted"] else 1),
                    3,
                )
                for k in summary[0][key]
            },
        )


if __name__ == "__main__":
    run()
