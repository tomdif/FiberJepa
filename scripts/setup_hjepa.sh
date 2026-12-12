#!/bin/bash
set -eu
if [ ! -d research/H-JEPA ]; then
 git clone https://github.com/kevinghst/H-JEPA.git research/H-JEPA
 git -C research/H-JEPA checkout 3cae9e340b2a9c8e00f2302ed1af8f9e9ab7f7c7
fi
test -x .hjenv/bin/python || uv venv .hjenv --python 3.11
uv pip install --python .hjenv/bin/python torch==2.7.1 torchvision==0.22.1 torchaudio==2.7.1 numpy==2.2.6 loguru tabulate gymnasium==1.2.3 einops h5py scipy hdf5plugin tqdm gdown typer rich mujoco==3.14.0 dm_control==1.0.47 pygame pymunk==7.2.0 shapely ogbench==1.2.1 minigrid opencv-python-headless scikit-learn hydra-core pyyaml imageio requests decord==0.6.0 lightning==2.5.5 pytorch-lightning==2.5.5 torchmetrics==1.8.2 transformers==5.9.0
