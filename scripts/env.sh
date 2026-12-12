#!/usr/bin/env bash
# Source from the checkout root so experiment paths resolve consistently.
if [[ ! -f pyproject.toml || ! -f fiber/anchor.py ]]; then
  echo "Run from the FiberJepa checkout root." >&2
  return 1
fi
if [[ -x .venv/bin/python ]]; then
  source .venv/bin/activate
fi
export PYTHONPATH="$PWD"
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1
export MUJOCO_GL=egl PYOPENGL_PLATFORM=egl SDL_VIDEODRIVER=dummy PYGAME_HIDE_SUPPORT_PROMPT=1
export INTACT_CODE="$PWD/research/INTACT-JEPA"
if [[ -d external/gl/usr/lib/x86_64-linux-gnu ]]; then
  export LD_LIBRARY_PATH="$PWD/external/gl/usr/lib/x86_64-linux-gnu:${LD_LIBRARY_PATH:-}"
fi
mkdir -p data models logs results reports scratch
