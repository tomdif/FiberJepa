"""Evaluate ANY frozen universal Fiber-JEPA checkpoint on Tempo spoken composition & refusal.

Two clean stages (zero leakage; train strictly on `teach`, calibrate strictly on `check`,
evaluate on held-out unseen phrases + unseen voices `paired`):
  1. `--encode-and-fit MODEL`: re-encode `teach`/`check`/`paired` phrases with the frozen
     universal checkpoint via `espeak-ng`, train 3-seed `RequestV2`, calibrate refusal on
     `check`, and save held-out `paired` logits to an `.npz` file.
  2. `--score-logits NPZ`: evaluate the saved `paired` logits locally against the exact
     registered Tempo kinematic reference frame, `Complete`/`Separate` baselines, and
     voice+video composition with paired bootstrap 95% confidence intervals.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch

from fiber.multimodal import load_checkpoint
from fiberjepa import Predictor, request
from fiberjepa.steering import concepts_input, modifier_tokens

from . import modifier_data as old
from . import tempo_request_v2 as rv2
from . import tempo_words as words

BATCH = 32


def _speak(text: str, voice: str, speed: int, espeak_bin: str, env: dict[str, str]):
    r = subprocess.run(
        [espeak_bin, "-v", voice, "-s", str(speed), "--stdout", "--stdin"],
        input=(text + "\n").encode(),
        timeout=20,
        capture_output=True,
        check=True,
        env=env,
    )
    return old.signal(r.stdout)


@torch.inference_mode()
def encode_split(bundle, split: str, device: torch.device, espeak_root: Path | None):
    rows, voices = words.words(split)
    lines = [s for s, _ in rows]
    env = dict(os.environ)
    espeak_bin = "espeak-ng"
    if espeak_root is not None:
        espeak_bin = str(espeak_root / "bin" / "espeak-ng")
        lib_dir = str(espeak_root / "lib" / "x86_64-linux-gnu")
        env["LD_LIBRARY_PATH"] = f"{lib_dir}:{env.get('LD_LIBRARY_PATH', '')}"
        data_dir = espeak_root / "lib" / "x86_64-linux-gnu" / "espeak-ng-data"
        if data_dir.exists():
            env["ESPEAK_DATA_PATH"] = str(data_dir)
    p = Predictor(bundle)
    keys, local = [], []
    with ThreadPoolExecutor(max_workers=6) as pool:
        for v in (None, *voices):
            feats, toks = [], []
            for j in range(0, len(lines), BATCH):
                part = lines[j : j + BATCH]
                if v is None:
                    x = {"text": p.text(part)}
                else:
                    wav = list(pool.map(lambda s: _speak(s, *v, espeak_bin, env), part))
                    x = {
                        "audio": p.speech(
                            torch.nn.utils.rnn.pad_sequence(wav, batch_first=True),
                            torch.tensor([len(w) for w in wav]),
                        )
                    }
                feats.append(concepts_input(p, x).cpu().numpy())
                toks.append(modifier_tokens(p, x).half().cpu().numpy())
            keys.append(np.concatenate(feats))
            local.append(np.concatenate(toks))
    w_pad = np.pad(local[0], ((0, 0), (0, 64 - local[0].shape[1]), (0, 0)))
    tokens = np.concatenate((w_pad[None], np.stack(local[1:])))
    return {
        "keys": torch.from_numpy(np.stack(keys)),
        "tokens": torch.from_numpy(tokens),
        "labels": torch.tensor([k for _, k in rows], dtype=torch.long),
    }


def encode_and_fit(a):
    t0 = time.perf_counter()
    device = torch.device(a.device)
    bundle = load_checkpoint(a.encode_and_fit, device=device)
    tables = {}
    for split in ("teach", "check", "paired"):
        tables[split] = encode_split(bundle, split, device, a.espeak_root)
        print(
            f"encoded {split}: keys={tuple(tables[split]['keys'].shape)} ({time.perf_counter() - t0:.1f}s)",
            flush=True,
        )
    raw_paired, cal_paired, cal_check = [], [], []
    for seed in rv2.SEEDS:
        m = rv2.fit_seed(tables["teach"], seed, device, steps=a.steps)
        cal, cl, cz = rv2.calibrate_seed(m, tables["teach"], tables["check"], device)
        pl, pz = rv2.extract(m, tables["paired"], device)
        raw_paired.append(pl)
        cal_paired.append(rv2.apply_calibration(cal, pl, pz))
        cal_check.append(rv2.apply_calibration(cal, cl, cz))
        # Quick factor-argmax sanity report on paired speech
        cal_p = cal_paired[-1]
        y_p = tables["paired"]["labels"].numpy()
        pred_code = np.where(
            cal_p[..., 6] > cal_p[..., 5],
            6,
            2 * cal_p[..., :3].argmax(-1) + cal_p[..., 3:5].argmax(-1),
        )
        sp = pred_code[1:] == y_p
        tx = pred_code[:1] == y_p
        hold = np.isin(y_p, [1, 5])
        print(
            f"seed {seed} ({time.perf_counter() - t0:.1f}s) "
            f"speech_all={100 * sp.mean():.2f}% speech_missing={100 * sp[:, hold].mean():.2f}% "
            f"text_all={100 * tx.mean():.2f}% text_missing={100 * tx[:, hold].mean():.2f}%",
            flush=True,
        )
    out = a.out or Path(f"results/multimodal/tempo_universal/{a.encode_and_fit.stem}_paired.npz")
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        out,
        model=np.array(a.encode_and_fit.stem),
        sha256=np.array(bundle.info["sha256"]),
        raw_paired=np.stack(raw_paired).astype(np.float32),
        cal_paired=np.stack(cal_paired).astype(np.float32),
        cal_check=np.stack(cal_check).astype(np.float32),
        labels_paired=tables["paired"]["labels"].numpy(),
        labels_check=tables["check"]["labels"].numpy(),
    )
    print("Saved", out, flush=True)


def score_logits(a):
    from fiberjepa import tempo

    from . import tempo_forecasts as pred
    from . import tempo_report as trep
    from . import tempo_request as orig_req
    from . import tempo_scoring as score

    with np.load(a.score_logits, allow_pickle=False) as d:
        model_name = str(d["model"].item())
        sha256 = str(d["sha256"].item())
        raw_paired = d["raw_paired"].astype(np.float64)
        cal_paired = d["cal_paired"].astype(np.float64)
        cal_check = d["cal_check"].astype(np.float64)
        y_p = d["labels_paired"]
        y_c = d["labels_check"]

    frame = orig_req.reference()
    base_paired = pred.answers("paired")
    base_complete = rv2.summarize_language(base_paired["complete"], y_p, frame)
    base_separate = rv2.summarize_language(base_paired["separate"], y_p, frame)
    uni_raw = rv2.summarize_language(raw_paired, y_p, frame)
    uni_cal = rv2.summarize_language(cal_paired, y_p, frame)
    uni_chk = rv2.summarize_language(cal_check, y_c, frame)

    turn_m = pred.answers("turn")
    new_m = pred.answers("new")
    turn_end = trep.movements("turn")[0]["endpoint"]
    new_end = trep.movements("new")[0]["endpoint"]
    turn_coords = frame.encode(tempo.moments(turn_m["detail_video_local"]))
    new_coords = frame.encode(tempo.moments(new_m["detail_video_local"]))

    def eval_comp(logits_3seed, coords, end_arr, rule="sum"):
        return np.stack(
            [
                score.episode(frame, logits_3seed[s, 1:], coords[s], end_arr, rule=rule)["solved"]
                for s in range(3)
            ]
        ).mean(0)

    base_comp_sum = eval_comp(base_paired["complete"], turn_coords, new_end, rule="sum")
    base_sep_fields = eval_comp(base_paired["separate"], turn_coords, new_end, rule="fields")
    uni_comp_sum = eval_comp(cal_paired, turn_coords, new_end, rule="sum")
    uni_comp_fields = eval_comp(cal_paired, turn_coords, new_end, rule="fields")
    uni_comp_rev = eval_comp(cal_paired, new_coords, turn_end, rule="sum")

    def speech_family_acc(logits_3seed, mask_fn):
        chosen = request.edits(logits_3seed, frame)[:, 1:]
        good = (chosen == y_p).astype(float).reshape(3, 4, 24, 4, 7)
        return mask_fn(good).mean((0, 1, 3, 4))

    summary = dict(
        model=model_name,
        sha256=sha256,
        check_calibrated=uni_chk,
        paired_language=dict(
            baseline_complete=base_complete,
            baseline_separate=base_separate,
            universal_raw=uni_raw,
            universal_calibrated=uni_cal,
        ),
        paired_gains_speech=dict(
            all_vs_complete=score.interval(
                speech_family_acc(cal_paired, lambda g: g)
                - speech_family_acc(base_paired["complete"], lambda g: g)
            ),
            all_vs_separate=score.interval(
                speech_family_acc(cal_paired, lambda g: g)
                - speech_family_acc(base_paired["separate"], lambda g: g)
            ),
            missing_vs_complete=score.interval(
                speech_family_acc(cal_paired, lambda g: g[..., [1, 5]])
                - speech_family_acc(base_paired["complete"], lambda g: g[..., [1, 5]])
            ),
            missing_vs_separate=score.interval(
                speech_family_acc(cal_paired, lambda g: g[..., [1, 5]])
                - speech_family_acc(base_paired["separate"], lambda g: g[..., [1, 5]])
            ),
            refusal_vs_complete=score.interval(
                speech_family_acc(cal_paired, lambda g: g[..., [6]])
                - speech_family_acc(base_paired["complete"], lambda g: g[..., [6]])
            ),
        ),
        composition_turn_to_new=dict(
            baseline_complete_sum=round(100.0 * float(base_comp_sum.mean()), 2),
            baseline_separate_fields=round(100.0 * float(base_sep_fields.mean()), 2),
            universal_sum=round(100.0 * float(uni_comp_sum.mean()), 2),
            universal_fields=round(100.0 * float(uni_comp_fields.mean()), 2),
            universal_new_to_turn_sum=round(100.0 * float(uni_comp_rev.mean()), 2),
            gain_sum_vs_complete=score.interval(uni_comp_sum - base_comp_sum),
            gain_fields_vs_separate=score.interval(uni_comp_fields - base_sep_fields),
        ),
    )
    out = a.out or Path(f"benchmarks/multimodal/scores/tempo/{model_name}_tempo_summary.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2), flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--encode-and-fit", type=Path)
    p.add_argument("--score-logits", type=Path)
    p.add_argument("--espeak-root", type=Path)
    p.add_argument("--steps", type=int, default=rv2.STEPS)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--out", type=Path)
    a = p.parse_args()
    if a.encode_and_fit is not None:
        encode_and_fit(a)
    elif a.score_logits is not None:
        score_logits(a)
    else:
        raise SystemExit("Pass --encode-and-fit or --score-logits")


if __name__ == "__main__":
    main()
