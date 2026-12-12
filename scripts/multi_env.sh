# Activate the OGBench release and camera used in the multi-cube comparison.
source scripts/env.sh || return 1
export JEPA4R_OGBENCH="$PWD/research/ogbench"
export PYTHONPATH="$PWD:$PWD/external/multiverse:$PWD/research/ogbench:$PWD/research/JEPA4R"

