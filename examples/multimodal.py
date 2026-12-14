"""Try one checkpoint on two doors, two friction trials, and optional local recordings.

Run with 'python -m examples.multimodal' from the source checkout. No simulator
installation, network or raw training data is needed after fetching the bundle.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import wave
from pathlib import Path

import numpy as np
import torch

from experiments.multimodal import shear
from experiments.multimodal.intent import WORDS
from fiber.multimodal import (
    Query,
    Signal,
    SpeechFeatures,
    encode_text,
    load_checkpoint,
    predict_batch,
)

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "benchmarks" / "multimodal" / "data"
ROOM_SHA = "144c688785015f07c1422abee6082840a3f6ab4b56a96f436a1b640231045f4c"


def clip(path):
    with wave.open(str(path), "rb") as f:
        if (f.getframerate(), f.getnchannels(), f.getsampwidth()) != (
            16000,
            1,
            2,
        ) or not 1 <= f.getnframes() <= 16000:
            raise ValueError("Use a mono 16 kHz, 16-bit PCM WAV of at most one second")
        pcm = np.frombuffer(f.readframes(f.getnframes()), dtype="<i2").astype(np.float32) / 32768
    return SpeechFeatures()(torch.from_numpy(pcm)[None])


def identify(model, embedding, source):
    names = json.loads((DATA / source / "labels.json").read_text())
    choices = model.target({"text": Signal.now(encode_text(names))})
    return [names[i] for i in (embedding @ choices.T)[0].topk(3).indices.tolist()]


def cart_cases(norm, seed):
    # Trajectories are generated independently of the network. Hide all values after time zero.
    sample = shear.generate(1, seed)
    cases = []
    state, force, commands = [
        torch.from_numpy(sample[k]).reshape(2, 11, -1) for k in ("state", "touch", "action")
    ]
    for i in range(2):
        observations = {
            "state": Signal(norm.normalize("state", state[i : i + 1, :3])),
            "touch": Signal(norm.normalize("touch", force[i : i + 1, :3])),
            "action": Signal(commands[i : i + 1, :2], times=torch.tensor([-2, -1])),
        }
        cases.append(Query(observations, [("state", 8), ("touch", 8)], commands[i : i + 1, 2:10]))
    return cases, state[:, -1, 2]


def door_cases(norm, world, j, cue):
    cases = []
    state = norm.normalize("state", torch.from_numpy(world["state"][j : j + 1]))
    plans = torch.from_numpy(world["plan"][j])
    for image in world["images"][j]:
        memory = {"state": Signal.now(state), "rgb": Signal.now(torch.from_numpy(image)[None])}
        cases.append(Query(memory, [("state", 8)], cue=cue))
        cases.extend(Query(memory, [("state", 8)], plan[None]) for plan in plans)
    return cases, state


def motion_case(norm, path):
    x = np.loadtxt(path, delimiter=",", dtype=np.float32)
    if x.shape != (64, 6) or not np.isfinite(x).all():
        raise ValueError("Supply 64 rows of six finite numbers without a header")
    measured = norm.normalize("state", torch.from_numpy(x)[None])
    return Query(
        {"state": Signal(measured)}, [("text", 0), ("state", 1), ("state", 4), ("state", 8)]
    )


@torch.inference_mode()
def run(a):
    torch.set_num_threads(1)
    # A custom path requires its owner's explicit checksum.
    sha = a.sha256
    if sha is None:
        receipt = ROOT / "benchmarks/artifacts/multimodal.json"
        if (
            not receipt.exists()
            or a.model.resolve() != (ROOT / "models/multimodal/unified_s0.pt").resolve()
        ):
            raise ValueError("Pass the checkpoint's SHA-256 with --sha256")
        sha = json.loads(receipt.read_text())["files"]["models/multimodal/unified_s0.pt"]["sha256"]
    pack = load_checkpoint(a.model, sha256=sha)
    model = pack.model
    if hashlib.sha256(a.rooms.read_bytes()).hexdigest() != ROOM_SHA:
        raise ValueError("Expected the released development scenes")
    report = dict(parameters=pack.info["count"], checkpoint=sha, room=a.room)
    if a.wav:
        # The decoded word is diagnostic. Use the continuous vector to choose paths.
        cue = model({"audio": Signal.now(clip(a.wav))}, [("text", 0)]).latent[:, 0]
        report["spoken_candidates"] = identify(model, cue, "speech")
    else:
        cue = model.target({"text": Signal.now(encode_text([a.word]))})
        report["written_cue"] = a.word
    with np.load(a.rooms, allow_pickle=False) as world:
        doors, current = door_cases(pack.calibration["tworoom"], world, a.room, cue)
        calibration = pack.calibration["shear"]
        cart, actual = cart_cases(calibration, a.seed)
        batch = doors + cart
        if a.motion:
            if "wisdm" not in pack.calibration:
                raise ValueError("Use a checkpoint trained on phone motion")
            batch.append(motion_case(pack.calibration["wisdm"], a.motion))
        # Exactly one prediction call for both camera scenes, both force trials and the phone.
        output = predict_batch(model, batch)
        values = torch.cat([y.values[:, :1, :2] for y in output[: len(doors)]]).reshape(2, 9, 2)
        delta = values - current
        scores = (delta[:, 1:] * delta[:, :1]).sum(-1)
        best = scores.argmax(-1)
        outcomes = []
        for door, i in enumerate(best.tolist()):
            target = world["trajectory"][a.room, door, i, -1]
            expected = pack.calibration["tworoom"].native("state", values[door, i + 1])
            outcomes.append(
                dict(
                    door=door,
                    program=i,
                    predicted_xy_px=[round(v, 2) for v in expected.tolist()],
                    simulated_xy_px=target.tolist(),
                )
            )
        report["doors"] = outcomes
    cart_values = torch.cat([x.values[:, 0, :3] for x in output[len(doors) : len(doors) + 2]])
    predicted = calibration.native("state", cart_values)[:, 2]
    report["cart_mm"] = {
        "prediction": [round(1000 * v, 3) for v in predicted.tolist()],
        "simulator": [round(1000 * v, 3) for v in actual.tolist()],
    }
    report["cart_mm"]["correct_order"] = bool(
        (predicted[1] - predicted[0]) * (actual[1] - actual[0]) > 0
    )
    if a.motion:
        report["activity_candidates"] = identify(model, output[-1].latent[:, 0], "wisdm")
        report["next_400ms"] = (
            pack.calibration["wisdm"].native("state", output[-1].values[0, 3, :6]).tolist()
        )
    return report


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", type=Path, default=ROOT / "models/multimodal/unified_s0.pt")
    p.add_argument("--sha256")
    p.add_argument("--rooms", type=Path, default=ROOT / "results/multimodal/rooms/dev.npz")
    p.add_argument("--room", type=int, default=0, choices=range(64), metavar="0..63")
    cue = p.add_mutually_exclusive_group()
    cue.add_argument(
        "--word",
        choices=WORDS,
        default="left",
        help="Use left/right in even rooms, up/down in odd rooms",
    )
    cue.add_argument(
        "--wav",
        type=Path,
        help="Say the direction in English. Provide 16 kHz mono signed 16-bit PCM.",
    )
    p.add_argument("--seed", type=int, default=42, help="Seed for the two simulated pad motions")
    p.add_argument("--motion", type=Path, help="Phone motion, 64 rows by six channels, 20 Hz CSV")
    return p


if __name__ == "__main__":
    print(json.dumps(run(parser().parse_args()), indent=2))
