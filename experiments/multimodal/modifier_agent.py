"""An optional local, text-only language model chooses a validated timing tool argument."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from fiberjepa.steering import Edit

from .modifier_phrases import phrases

MODEL = "Qwen/Qwen2.5-0.5B-Instruct"
REVISION = "7ae557604adf67be50417f59c2c2f167def9a775"
OPTIONS = "ABCDEFG"
SYSTEM = """You classify requests to change the timing of an existing move. Pick one letter.
A slow down
B slow down and make the movement smooth or steady
C keep the current speed
D make the movement smooth or steady, at normal speed
E speed up
F speed up and make the movement smooth or steady
G decline a stop, a conflict, an unrelated request, or a change of destination
Default to normal speed for smoothing alone. Default to no smoothing for speed alone.
Examples:
move slower -> A
move faster -> E
keep this pace -> C
reduce speed and avoid jerks -> B
wait -> G
speed up and keep it steady -> F
keep the same pace and keep it smooth -> D
Choose the letter that best describes the next request. Only reply with the letter."""


def tool(letter):
    """Constrain language output to the Edit schema. Inputs cannot redirect a trajectory."""
    if type(letter) is not str or len(letter) != 1 or letter not in OPTIONS:
        raise ValueError("Expected one tool option")
    return Edit.decode(OPTIONS.index(letter)).to_dict()


def prompt(tokenizer, text):
    if type(text) is not str or not 0 < len(text.strip()) or len(text.encode()) > 96:
        raise ValueError("Expected one short edit")
    return tokenizer.apply_chat_template(
        [{"role": "system", "content": SYSTEM}, {"role": "user", "content": text}],
        tokenize=False,
        add_generation_prompt=True,
    )


@torch.inference_mode()
def score(lines, device="cpu", batch=4):
    import transformers
    from transformers import AutoModelForCausalLM, AutoTokenizer

    kw = dict(revision=REVISION, local_files_only=True, trust_remote_code=False)
    tok = AutoTokenizer.from_pretrained(MODEL, **kw)
    tok.padding_side = "left"
    model = (
        AutoModelForCausalLM.from_pretrained(
            MODEL,
            **kw,
            dtype=torch.float32 if device == "cpu" else torch.float16,
            use_safetensors=True,
        )
        .to(device)
        .eval()
    )
    ids = [tok.encode(x, add_special_tokens=False) for x in OPTIONS]
    if batch <= 0 or any(len(x) != 1 for x in ids) or len({x[0] for x in ids}) != len(OPTIONS):
        raise ValueError("Expected single-token choices and positive batch size")
    options = torch.tensor([x[0] for x in ids], device=device)
    rows = []
    for start in range(0, len(lines), batch):
        inputs = tok(
            [prompt(tok, x) for x in lines[start : start + batch]],
            return_tensors="pt",
            add_special_tokens=False,
            padding=True,
        ).to(device)
        logits = model(**inputs, use_cache=False, logits_to_keep=1).logits[:, -1]
        rows.append(logits.index_select(1, options).float().cpu().numpy())
    values = np.concatenate(rows)
    if not np.isfinite(values).all():
        raise ArithmeticError("Invalid language logits")
    edits = [tool(OPTIONS[i]) for i in values.argmax(-1)]
    return dict(
        model=MODEL,
        revision=REVISION,
        parameters=model.num_parameters(),
        batch=batch,
        device=device,
        torch=str(torch.__version__),
        transformers=transformers.__version__,
        scores=values.tolist(),
        edits=edits,
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("split", choices=("dev", "test", "request"))
    cli.add_argument("--device", choices=("cpu", "cuda", "mps"), default="cpu")
    cli.add_argument("--request")
    args = cli.parse_args()
    if args.split == "request":
        doc = score([args.request], args.device)
        print(json.dumps(doc["edits"][0]))
    else:
        if (
            args.split == "test"
            and not Path("benchmarks/multimodal/frozen/modifiers.json").is_file()
        ):
            raise ValueError("Freeze the agent before scoring")
        rows = phrases()[args.split]
        doc = score([t for t, _ in rows], args.device)
        output = Path("results/multimodal/modifiers") / args.split / "agent.json"
        output.parent.mkdir(exist_ok=True, parents=True)
        output.write_text(json.dumps(doc, indent=2) + "\n")
        choices = [Edit.from_dict(o).code for o in doc["edits"]]
        print(
            doc["parameters"],
            "parameters",
            sum(x == y for x, (_, y) in zip(choices, rows, strict=True)),
            "of",
            len(rows),
        )
