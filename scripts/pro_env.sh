# For Push-T Pro at the revision pinned by CLEAR-LeWM, independent of the controller.
export LD_LIBRARY_PATH="${LD_LIBRARY_PATH:-}"
source pod_env.sh
export PYTHONPATH="$PWD:$PWD/research/jepa-dojo:$PWD/external/warp"
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1
