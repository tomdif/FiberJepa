#!/usr/bin/env bash
# Commit both V2 configurations before examining their scores.
set -euo pipefail
options=(--device cuda --flow 'models/path_{seed}.pt' --n 256 --iters 12 --sweep --rate 1 --offset 25 --schedule 25 --commit 25 --save-actions --seeds 0 42 3072)
python -u scripts/native.py pusht --agent bridge --seeds 0 42 3072
python -u scripts/run_bridge.py "${options[@]}" --budget 50 --tag bridge --splits official lewm test audit --history
python -u scripts/run_bridge.py "${options[@]}" --budget 50 --tag bridgeblind --splits official lewm test audit
python -u scripts/run_bridge.py "${options[@]}" --budget 25 --tag bridge --splits legacy --history
python -u scripts/run_bridge.py "${options[@]}" --budget 25 --tag bridgeblind --splits legacy
