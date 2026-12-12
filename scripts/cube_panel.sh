#!/bin/bash
set -euo pipefail
seed=$1
file=models/neural_cube_${seed}.pt
python -c "import torch; ck=torch.load('$file',map_location='cpu',weights_only=True); assert ck['step']==ck['steps']-1"
python -u scripts/run_neural.py cube "$file" --tag fiber --splits lewm official test
python -u scripts/run_neural.py cube "$file" --tag blind --no-history --splits lewm official
python -u scripts/run_neural.py cube "$file" --tag unprojected --iters 0 --splits lewm official
