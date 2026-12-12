#!/bin/bash
set -euo pipefail
if [[ ! -d research/jepa-dojo ]]; then
  git clone --filter=blob:none https://github.com/halcdev/jepa-dojo.git research/jepa-dojo
  git -C research/jepa-dojo checkout 24f06e93ef572a6c72ff5e7ee66b9609aec57e1b
fi
source scripts/pro_env.sh
mkdir -p data/pro results/pro/dev results/pro/test
uv pip install --no-deps --target external/warp 'warp-lang==1.19.0'
if [[ ! -e data/pro/play.pt ]]; then
  python -u -m jepa_dojo.pusht_pro.play --out data/pro/play.pt
fi
python -u - <<'PY'
import torch,warp
from jepa_dojo.pusht_pro import play
p=torch.load('data/pro/play.pt',weights_only=True,map_location='cpu')
print(warp.__version__,torch.__version__,play.digest(p['arrays']))
assert play.digest(p['arrays'])==play.REFERENCE_DIGEST
PY
