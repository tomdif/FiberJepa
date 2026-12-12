#!/bin/bash
set -euo pipefail
# Three frozen methods with identical observations and task order.
run_v3() {
  python -u scripts/verify_push.py --seeds 0 42 3072 --direct --hidden models/hidden_{seed}.pt --weight 0 "$@"
}
python -u scripts/run_bridge.py --device cuda --seeds 0 42 3072 --offset 25 --budget 50 --commit 25 \
    --schedule 25 --sweep --rate 1 --n 256 --iters 12 --flow 'models/path_{seed}.pt' --history \
    --save-actions --tag bridge --splits prospective
run_v3 --tag covered --splits prospective
run_v3 --tag covered_control --contact 'models/contact_control_{seed}.pt' --splits prospective
# Public and previously evaluated panels, for description only.
run_v3 --tag covered --splits official test
run_v3 --tag coveredblind --no-history --splits lewm official test
