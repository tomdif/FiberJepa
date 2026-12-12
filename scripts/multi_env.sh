# Activate the OGBench release and camera used in the multi-cube comparison.
source scripts/env.sh || return 1
# JEPA4R checks that already imported code resolves inside this exact directory.
if [[ ! -d research/ogbench/ogbench || ! -d research/JEPA4R/jepa4r ]]; then
  echo "Fetch the sources with python tools/checkout.py JEPA4R ogbench" >&2
  return 1
fi
JEPA4R_OGBENCH="$(cd research/ogbench && pwd -P)" || return 1
export JEPA4R_OGBENCH
export PYTHONPATH="$PWD:$PWD/external/multiverse:$JEPA4R_OGBENCH:$PWD/research/JEPA4R"
