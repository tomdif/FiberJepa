#!/bin/bash
# Run only completely trained checkpoints. Resuming never skips a different configuration.
set -euo pipefail
seed=$1
shift
for spec in "$@"; do
 case "$spec" in
   fiber) name=neural; iters=2; panels=(audit) ;;
   unprojected) name=neural; iters=0; panels=(test audit) ;;
   aligned|inverse) name=$spec; iters=0; panels=(official lewm test audit) ;;
   *) exit 2 ;;
 esac
 ck="models/${name}_cube_${seed}.pt"
 python -c "import torch; obj=torch.load('$ck',map_location='cpu',weights_only=True); assert obj['step']==obj['steps']-1 and obj['seed']==$seed"
 python -u scripts/run_neural.py cube "$ck" --tag "$spec" --iters "$iters" --batch 5 --splits "${panels[@]}"
done
