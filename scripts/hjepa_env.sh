# Run from the project root after scripts/setup_hjepa.sh
source .hjenv/bin/activate
export PYTHONPATH="$PWD:$PWD/research/H-JEPA"
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1
export MUJOCO_GL=egl PYOPENGL_PLATFORM=egl SDL_VIDEODRIVER=dummy PYGAME_HIDE_SUPPORT_PROMPT=1
if [[ -d external/gl ]]; then
  export LD_LIBRARY_PATH="$PWD/external/gl/usr/lib/x86_64-linux-gnu:${LD_LIBRARY_PATH:-}"
fi
