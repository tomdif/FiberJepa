#!/usr/bin/env bash
# Launch in the Fiber-JEPA root after installing the adapter into the pinned checkout.
set -euo pipefail
export LC_ALL=C
sha256sum --quiet -c benchmarks/paarbench/{delta,slope}.sha256
mkdir -p logs
cd research/PAARBench
unset PYTHONPATH VIRTUAL_ENV
# shellcheck disable=SC1091
source .venv/bin/activate
export PYTHONUNBUFFERED=1 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
export PYGAME_HIDE_SUPPORT_PROMPT=1 SDL_VIDEODRIVER=dummy WANDB_MODE=disabled
export HF_HUB_DISABLE_TELEMETRY=1 HF_HUB_DISABLE_XET=1 HF_HUB_DOWNLOAD_TIMEOUT=150
test "$(git rev-parse HEAD)" = 0695d8e0649575ecc025a802a4ba0c9de0da4824
git diff --exit-code --quiet HEAD
for name in adapter.py method.yaml README.md; do
    cmp "../../experiments/paarbench/fiber_slope/$name" "methods/fiber_slope/$name"
done
cmp ../../experiments/paarbench/charts.py methods/fiber_slope/fiber_chart_core.py
cmp ../../experiments/paarbench/delta.py methods/fiber_slope/fiber_delta_core.py
cmp ../../experiments/paarbench/fiber_delta/adapter.py methods/fiber_slope/fiber_delta_runtime.py
cmp ../../experiments/paarbench/fiber_bridge/adapter.py methods/fiber_slope/fiber_bridge_core.py
for f in ../../models/paar-{charts,delta,slope}/*.pt; do
    cmp "$f" "methods/fiber_slope/$(basename "$f")"
done
grep 'pushobj_eval/val_' TARGETS.sha256 | sha256sum --quiet -c
grep -E 'checkpoints/(pushobj_shape_shift|pusht_visual_shift)/' CHECKPOINTS.sha256 | sha256sum --quiet -c
python scripts/validate_method.py fiber_slope
for setting in pushobj_shift continued pushobj pusht; do
    echo "$setting start $(date -u)"
    if [[ "$setting" == continued ]]; then
        PYTHONPATH=../..:. python -m experiments.paarbench.slope_control >../../logs/slope_continued.log 2>&1
    else
        python scripts/evaluate.py fiber_slope --setting "$setting" --gpus 0 >"../../logs/slope_$setting.log" 2>&1
    fi
    echo "$setting finish $(date -u)"
done
