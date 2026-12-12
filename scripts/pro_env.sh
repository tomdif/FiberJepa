#!/usr/bin/env bash
# Source from the checkout root, after installing requirements/pro.txt.
source scripts/env.sh || return 1
export PYTHONPATH="$PWD:$PWD/research/jepa-dojo"
if [[ -d external/warp ]]; then
  export PYTHONPATH="$PYTHONPATH:$PWD/external/warp"
fi
