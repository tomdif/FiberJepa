# Reproducing the R1Pro pilot

The [public protocol](public-protocol.md) uses the stock evaluator in Stanford's [Isaac Sim 6.2 migration](https://github.com/StanfordVL/BEHAVIOR-1K/commit/cd28eb2f978d3120c9ef8fd6ec0d4e3b25741def). It is a local compatibility experiment. For an official evaluation follow the [challenge instructions](https://github.com/StanfordVL/BEHAVIOR-1K/blob/main/docs/challenge/evaluation.md), which prescribe a different revision.

**To verify the published numbers you do not need Isaac Sim, the data bundle or a GPU.** From the repository root, use the project's normal environment with NumPy and SciPy. The first command checks the summary against the public CSV. The next commands verify the original records and reconstruct the first planned arm motion.

```bash
python -m experiments.behavior.records public
python tools/artifacts.py fetch radio-public radio-models
python -m experiments.behavior.records public --root results/behavior-public
python -m experiments.behavior.reach_pairs --root results/behavior-public
```

## Run a new simulation

Use a host with an RTX-capable GPU, working Vulkan and NVIDIA graphics libraries. We used Ubuntu 24.04.5, RTX PRO 6000 Blackwell Server Edition, driver 595.112.07, two separate Python 3.12.3 environments and a headless display. The GPU was shared with other experiments. The wall-clock fields are observations of those runs, unsuitable for comparing the speed of the controllers.

1. In the policy environment, follow [the model setup](README.md#verify-or-retrain) through `fetch radio-models`. Downloading the demonstration videos is unnecessary for policy execution. Below we assume that interpreter is at `.venv-radio/bin/python`.
2. Install the licensed simulator and assets separately. Review NVIDIA's and Stanford's terms before proceeding. The upstream installer handles consent. We installed the 2026 task instances, robot assets and BEHAVIOR-1K assets in a dataset directory outside the source tree. Point `OMNIGIBSON_DATA_PATH` there for both installation and execution. The following shows the layout and key setup steps. Adapt the paths for your machine.
3. Return to the Fiber-JEPA root to start the runner. Use a fresh output directory to keep the published files intact. Keep port 8124 local and available.

```bash
export OMNIGIBSON_DATA_PATH="$HOME/behavior-data"
export OG="$HOME/BEHAVIOR-1K"
export SIM="$HOME/behavior-py312"
git clone https://github.com/StanfordVL/BEHAVIOR-1K.git "$OG"
git -C "$OG" checkout cd28eb2f978d3120c9ef8fd6ec0d4e3b25741def
python3.12 -m venv "$SIM"
(
  source "$SIM/bin/activate"
  cd "$OG"
  export PIP_EXTRA_INDEX_URL=https://pypi.nvidia.com
  bash setup.sh --confirm-no-conda --omnigibson --bddl --joylo --eval --dataset
)
```

The simulator setup is version-sensitive. The first attempt lacked the NVIDIA-index build of `opencv-python-headless-noffmpeg==4.14.0.94rc3`. We used the NVIDIA index and installed that build. The optional `torch-cluster` wheel was unavailable. The final simulator environment included Isaac Sim 6.2.0.0, torch 2.11.0 with CUDA 13.0, numba 0.66.0, llvmlite 0.48.0 and warp-lang 1.18.0. See the [simulator](behavior-versions.json) and [policy](policy-versions.json) package inventories. They record what was installed on this host. They are **not** dependency lock files. The policy environment passed `pip check`. The simulator had [ten reported dependency conflicts](simulator-check.txt) even though it could run this task. An upstream installation today may resolve different versions.

```bash
export OMNIGIBSON_HEADLESS=1 OMNIGIBSON_NO_WINDOW=1
export PXR_WORK_THREAD_LIMIT=16 TBB_NUM_THREADS=16 NUMEXPR_NUM_THREADS=6
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=2
.venv-radio/bin/python -m experiments.behavior.public verify --repo "$OG"
.venv-radio/bin/python -m experiments.behavior.public run --repo "$OG" \
  --sim "$SIM/bin/python" --root runs/my-radio --port 8124
```

Verification checks the revision, tracked files, evaluator hashes, selected dependencies, model files and policy source against the [pre-run registration](public-lock.json). The original run used CPU affinity 0–23. Each group starts a fresh policy server and evaluator. Loading a group can take several minutes. A complete group can be verified on restart. An interrupted group needs review under the [predeclared rules](public-protocol.md).

The policy consumes the head RGB image, linear depth and robot state. Only the generated commands, observation digests and numeric records are released. A sensor hash cannot reconstruct the image. Numeric verification checks the file receipts, proposal accounting, task and scoring fields. A new simulation may have different pixels and trajectories.
