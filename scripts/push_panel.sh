#!/bin/bash
# Full rollout, open loop, and ablations at fixed d=25.
set -euo pipefail
device=${1:-cuda}
export PYTHONPATH="$PWD"
for seed in 0 42 3072; do
 opts=("models/push_${seed}.pt" --device "$device" --n 192 --iters 10 --slack 2 --edge --startup 1.6)
 python -u scripts/run_push.py "${opts[@]}" --tag fiber --splits lewm official test
 python -u scripts/run_push.py "${opts[@]}" --tag blind --no-history --splits lewm official test
 python -u scripts/run_push.py "${opts[@]}" --tag fiber --budget 25 --splits legacy
 python -u scripts/run_push.py "${opts[@]}" --tag blind --no-history --budget 25 --splits legacy
done
for mode in inverse unprojected raw uniform; do
 for seed in 0 42 3072; do
  python -u scripts/run_push.py "models/push_${seed}.pt" --device "$device" --n 192 --iters 10 --slack 2 --edge --startup 1.6 --mode "$mode" --splits official lewm test
 done
done
python -u scripts/run_push.py models/push_0.pt --device "$device" --edge --startup 1.6 --mode linear --splits official lewm test
