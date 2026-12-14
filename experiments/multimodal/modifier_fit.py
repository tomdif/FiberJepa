"""Fit supervised, shared readouts for two editable movement fields."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from fiberjepa.modifier import VARIANTS, Readout, codes
from fiberjepa.steering import CHECKPOINT

from .download import digest
from .modifier_data import LOCK, ROOT, data_sha, rows_for, voices_for

STEPS = 1050
SEED = 431
WEIGHTS = Path("models/multimodal/modifiers")


def cached(split):
    directory = ROOT / split
    if split == "test" and not LOCK.is_file():
        raise ValueError("Freeze the readout first")
    meta = json.loads((directory / "features.json").read_text())
    if meta["checkpoint"] != CHECKPOINT or meta["phrases"] != list(map(list, rows_for(split))):
        raise ValueError("Wrong features")
    with np.load(directory / "features.npz", allow_pickle=False) as f:
        if any(data_sha(f[k]) != v for k, v in meta["arrays"].items()):
            raise ValueError("Changed features")
        x = torch.from_numpy(np.concatenate((f["text"][None], f["audio"])))
        y = torch.tensor(f["labels"])
    with np.load(Path("scratch/modifier_tokens") / (split + ".npz"), allow_pickle=False) as f:
        a = torch.from_numpy(f["audio"])
        t = torch.from_numpy(f["text"])
        if meta["tokens"] != [data_sha(row.numpy()) for row in [t, *a]]:
            raise ValueError("Changed local features")
        tok = torch.cat((F.pad(t, (0, 0, 0, a.shape[2] - t.shape[1]))[None], a))
    if (
        len(x) != len(voices_for(split)) + 1
        or tok.shape[:2] != x.shape[:2]
        or not tok.ne(0).any(-1).any(-1).all()
    ):
        raise ValueError("Incomplete observations")
    return x, tok, y


def objective(logits, rep, labels, paired):
    # Paired loss is used only when the first half is text and the second speech.
    speed = F.cross_entropy(logits[:, :4], labels // 2)
    if (labels != 6).any():
        smooth = F.cross_entropy(logits[:, 4:], (labels % 2).masked_fill(labels == 6, -100))
    else:
        smooth = logits[:, 4:].sum() * 0
    loss = speed + smooth
    if paired:
        text, voice = F.normalize(rep, dim=1).chunk(2)
        loss = loss + 0.4 * (1 - (text * voice).sum(-1)).mean()
    return loss


SEEDS = (SEED, 744, 1193)
ARMS = ("both", "voice", "writing")


def schedule(rng, n, voices, arm):
    if arm not in ARMS or voices < 2:
        raise ValueError("Expected a valid training comparison and at least two voices")
    examples = torch.randint(n, (48,), generator=rng)
    idx = examples.repeat(2)
    chosen = torch.randint(1, voices + 1, examples.shape, generator=rng)
    first = torch.zeros_like(examples)
    if arm == "voice":
        # A nonzero cyclic shift gives a second voice of the same words.
        first = chosen % voices + 1
    if arm == "writing":
        chosen = torch.zeros_like(examples)
    return idx, torch.cat([first, chosen])


def fit(data, variant, seed=SEED, arm="both"):
    x, tok, y = data
    torch.manual_seed(seed)
    rng = torch.Generator().manual_seed(seed + 490)
    head = Readout(variant)
    clean = {"both": x, "voice": x[1:], "writing": x[:1]}[arm]
    head.normalize(clean.flatten(0, 1))
    opt = torch.optim.AdamW(head.parameters(), lr=0.002, weight_decay=0.01)
    history = []
    for i in range(STEPS):
        idx, v = schedule(rng, len(y), len(x) - 1, arm)
        logits, z = head(x[v, idx], tok[v, idx])
        loss = objective(logits, z, y[idx], variant == "paired")
        opt.zero_grad(set_to_none=True)
        loss.backward()
        norm = torch.nn.utils.clip_grad_norm_(head.parameters(), 1.0, error_if_nonfinite=True)
        rate = 0.0001 + 0.00095 * (1 + math.cos(math.pi * i / (STEPS - 1)))
        opt.param_groups[0]["lr"] = rate
        opt.step()
        history.append([float(loss.detach()), float(norm), rate])
    if not all(torch.isfinite(p).all() for p in head.parameters()):
        raise ArithmeticError("Invalid readout")
    return head.eval(), np.asarray(history)


@torch.inference_mode()
def score(head, data, split, variant):
    x, tok, y = data
    logits = torch.stack(
        [
            torch.cat([head(x[j, i : i + 64], tok[j, i : i + 64])[0] for i in range(0, len(y), 64)])
            for j in range(len(x))
        ]
    )
    code = codes(logits.flatten(0, 1)).view(len(x), -1)
    hits = (code == y[None]).sum(-1).tolist()
    print(split, variant, "exact per rendering (text first)", hits, "of", len(y), flush=True)
    np.savez_compressed(
        ROOT / split / (variant + ".npz"), logits=logits.numpy(), codes=code.numpy()
    )


RECIPES = {v: ("train", v) for v in VARIANTS}
RECIPES.update(
    {
        "balanced": ("balance", "patches"),
        "aligned": ("balance", "paired"),
        "combined": ("combined", "paired"),
    }
)


def comparison(arm, seed):
    if arm not in ARMS or seed not in SEEDS:
        raise ValueError("Unexpected comparison")
    return "balanced" if arm == "both" and seed == SEED else f"balanced_{arm}_{seed}"


CONTROLS = {comparison(arm, s): (arm, s) for s in SEEDS for arm in ARMS}
RECIPES.update({n: ("balance", "patches") for n in CONTROLS})


def run(split, recipes, *, repeat=False):
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    WEIGHTS.mkdir(parents=True, exist_ok=True)
    data = cached(split)
    if split == "dev":
        if LOCK.exists() and not repeat:
            raise ValueError("Do not overwrite a frozen run")
        sets = {}
    else:
        lock = json.loads(LOCK.read_text())
    for recipe in recipes:
        source, variant = RECIPES[recipe]
        dest = WEIGHTS / (recipe + ".pt")
        if split == "dev":
            for key in ["train", "balance"] if source == "combined" else [source]:
                if key not in sets:
                    sets[key] = cached(key)
            if source == "combined" and source not in sets:
                sets[source] = tuple(
                    torch.cat([x, y], dim=dim)
                    for x, y, dim in zip(sets["train"], sets["balance"], (1, 1, 0), strict=True)
                )
            arm, seed = CONTROLS.get(recipe, ("both", SEED))
            head, trace = fit(sets[source], variant, seed, arm)
            if repeat:
                ref = torch.load(dest, map_location="cpu", weights_only=True)["model"]
                for key, w in head.state_dict().items():
                    torch.testing.assert_close(w, ref[key], rtol=0, atol=0)
                with np.load(ROOT / "train" / (recipe + ".npz"), allow_pickle=False) as tr:
                    np.testing.assert_array_equal(tr["trace"], trace)
                print(recipe, "identical training trace and weights", flush=True)
                continue
            torch.save(
                dict(checkpoint=CHECKPOINT, variant=variant, seed=seed, model=head.state_dict()),
                dest,
            )
            np.savez_compressed(ROOT / "train" / (recipe + ".npz"), trace=trace)
            sha = digest(dest)
        else:
            sha = lock["weights"][recipe]
            if sha != digest(dest):
                raise ValueError("Unexpected modifier weight file")
        score(Readout.restore(dest, sha256=sha), data, split, recipe)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("split", choices=("dev", "test"))
    parser.add_argument("--recipes", nargs="+", choices=tuple(RECIPES), default=list(RECIPES))
    parser.add_argument(
        "--repeat", action="store_true", help="Re-fit and check exact training and weight agreement"
    )
    args = parser.parse_args()
    if args.repeat and args.split != "dev":
        parser.error("Repeat is for training only")
    run(args.split, args.recipes, repeat=args.repeat)
