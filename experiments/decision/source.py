"""Keep each fitting split separate from the independent PushT decisions.

This module contains no interface to confirmation outcomes. The unsigned
case and candidate identifiers can only be used for grouping and reporting.
"""

from __future__ import annotations

import hashlib
import io
import json
import sys
import zipfile
from pathlib import Path

import numpy as np

from experiments.transfer.records import require, sha

HOME = Path("research/decision")
CODE = "39be59d06eb184a24fabf8bfa97c630e68ece842"
DATA = "05f2a0922f6d48345c6b870ff45d39cecd9aa400"
MODEL = "be170e07d9de744e20b54cb6512c9d54cec44939"
ZIP = "D-JEPA-supervision-v1.zip"
BASE = "D-JEPA-supervision-v1/pusht"
PROFILE = "pusht-relational"
PUBLIC = {
    ZIP: "adf9d62e5acf7a89574943e547167c968836f59809c3f9835eaa1649a21070f4",
    f"{PROFILE}/model.pt": "efea4301f605f681c7f85f934a6ecdcafa9984058f72be3be2d625bfc9e16941",
    f"{PROFILE}/config.json": "d8d5dcf8205e1a4ecd3d53c35c9857b65ad3f548d02f9755d8442c4d070c3ad1",
}
SOURCE = {
    "models/ordinal": "0308d1225992b2a81c7e3053debc1f49741e64311a1900229702bce7a9d342bc",
    "models/granular": "6536b69c54efec1259af01ee7afd5203837fddc8bd5663f1ba741874df970dde",
    "evaluation/inference": "9de6803689ee483eeaa6c251b7b06ddee7aea4392f9930b01744270ac2070995",
}
COUNT = 63
KEYS = (
    "features",
    "base_scores",
    "candidate_ids",
    "episode_ids",
    "start_ids",
    "candidate_actions",
    "lewm_future",
    "tdjepa_future",
    "lewm_goal",
    "tdjepa_goal",
    "lewm_cost",
    "tdjepa_cost",
)


def original(root):
    src = root / "D-JEPA" / "src"
    for key, h in SOURCE.items():
        require(sha(src / "djepa" / (key + ".py")) == h, "Incompatible D-JEPA implementation")
    for k, h in PUBLIC.items():
        if k != ZIP:
            require(sha(root / k) == h, k)
    sys.path.insert(0, str(src.resolve()))
    try:
        from djepa.evaluation import inference
    finally:
        sys.path.pop(0)
    require(
        Path(inference.__file__).resolve() == (src / "djepa/evaluation/inference.py").resolve(),
        "D-JEPA path",
    )
    return inference.predict


def dataset(root):
    require(sha(root / ZIP) == PUBLIC[ZIP], "D-JEPA archive")
    return zipfile.ZipFile(root / ZIP)


def archive(a, path, keys):
    with np.load(io.BytesIO(a.read(path)), allow_pickle=False) as d:
        return {k: d[k] for k in keys}


def load(a, part):
    require(part in ("train", "independent_256"), "Split")
    d = archive(a, f"{BASE}/{part}/inputs.npz", KEYS)
    n = 512 if part == "train" else 256
    ids = d["candidate_ids"]
    require(ids.shape == (n, COUNT) and (ids > 0).all(), "Candidate IDs")
    require(all(len(set(map(int, row))) == COUNT for row in ids), "Distinct candidates")
    require(
        d["features"].shape == (n, COUNT, 386) and d["base_scores"].shape == (n, COUNT), "Inputs"
    )
    require(d["candidate_actions"].shape == (n, COUNT, 25, 2), "Action shape")
    for wm in ("lewm", "tdjepa"):
        require(
            d[f"{wm}_future"].shape == (n, COUNT, 5, 192) and d[f"{wm}_goal"].shape == (n, 192),
            "Forecast",
        )
        require(d[f"{wm}_cost"].shape == (n, COUNT), "Bank")
    require(all(np.isfinite(q).all() for q in d.values()), "Finite inputs")
    require(len(np.unique(d["start_ids"])) == n, "Start identities")
    return d


def fitting(a):
    meta = json.loads(a.read(f"{BASE}/train/metadata.json"))
    x = load(a, "train")
    y = archive(a, f"{BASE}/train/labels.npz", ["success"])["success"]
    require(y.dtype == np.bool_ and y.shape == x["base_scores"].shape, "Training outcomes")
    calibration = np.isin(x["start_ids"], meta["relational_calibration_ids"])
    require(
        calibration.sum() == 64 and len(meta["relational_calibration_ids"]) == 64,
        "Original relational split",
    )
    require(
        not set(x["episode_ids"][calibration]) & set(x["episode_ids"][~calibration]),
        "Calibration overlaps training",
    )
    return x, y, calibration


def baseline(root, x):
    # Retain original mixed precision, batch size, threshold, and ID tiebreak.
    pred = original(root)
    obs = {k: x[k] for k in ("candidate_ids", "features", "base_scores")}
    result = pred(root / PROFILE, obs, batch_size=16)
    rank = result["selected_positions"]
    require(
        np.array_equal(obs["candidate_ids"][np.arange(len(rank)), rank], result["selected_ids"]),
        "Reference ID",
    )
    return rank


def digest(array):
    return hashlib.sha256(np.ascontiguousarray(array).tobytes()).hexdigest()
