#!/usr/bin/env bash
# Prepare the pinned benchmark. Pass --code-only for replay without generating play.
set -euo pipefail
case "${1:-}" in
  --code-only|"") ;;
  *) echo "Usage: bash scripts/pro_setup.sh [--code-only]" >&2; exit 2 ;;
esac
rev=24f06e93ef572a6c72ff5e7ee66b9609aec57e1b
upstream=research/jepa-dojo
if [[ ! -d "$upstream" ]]; then
  mkdir -p research
  git clone --no-checkout --filter=blob:none https://github.com/halcdev/jepa-dojo.git "$upstream"
  git -C "$upstream" checkout --detach "$rev"
fi
if [[ $(git -C "$upstream" rev-parse HEAD) != "$rev" ]]; then
  echo "Expected jepa-dojo at $rev. The existing checkout was left untouched." >&2
  exit 1
fi
source scripts/pro_env.sh
python tools/check_pro.py --upstream
if [[ "${1:-}" == --code-only ]]; then exit 0; fi
mkdir -p data/pro results/pro/dev results/pro/test
python - <<'PY'
import torch
import warp
assert torch.cuda.is_available(), "The training renderer needs a CUDA device."
assert warp.__version__ == "1.19.0", "Install the pinned Warp version."
PY
if [[ ! -e data/pro/play.pt ]]; then
  python -u -m jepa_dojo.pusht_pro.play --out data/pro/play.pt
fi
python - <<'PY'
import torch
from jepa_dojo.pusht_pro import play
record = torch.load("data/pro/play.pt", weights_only=True, map_location="cpu")
sig = play.digest(record["arrays"])
if sig != play.REFERENCE_DIGEST or sig != "8d3a37dad7a5":
    raise ValueError(f"Unexpected play digest {sig}")
print("Verified Push-T Pro play", sig)
PY
