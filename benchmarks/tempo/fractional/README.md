# Would a more accurate view solve more pushes?

Estimating how much of each edge pixel belongs to the object improved the measurements. All eight alternatives finished fewer holds than Tempo on the same 2,080 starts. The closest variant changed few decisions.

[Decisions](../../../experiments/tempo/fractional_trial.py) · [All starts](cases.csv) · [Counts](summary.json) · [Archive contents](../../artifacts/tempo-fractional.json) · [Download trajectories](https://github.com/tomdif/FiberJepa/releases/download/research-v1/tempo-fractional.zip)

Keep the original visible-edge board alignment. [Unmix](../../../experiments/tempo/fractional.py) the colors in each pixel to estimate a fractional contribution from the board, object and finger. `soft` uses these fractions directly, `edge` increases contrast and `hard` changes the binary cutoffs. `slopes` and `lines` estimate the rotation from points along the exposed edges with two different ways of weighting the pixels. `compass` applies that correction to the goal and uses changes in image moments to track the object. `trim` modifies the finger cutoff. `blend` adds a 35% weight on the observed edge rotation to the moment estimate.

## First check the same pictures

We used the three [latency streams](../latency/README.md) from development pairs 0, 12 and 22. For each we decoded 40 tasks and 25 images per task, compared with the corresponding simulator states only after sensing and pooled errors across the 3,000 frames. These CPU measurements describe one set of repeated trajectories. Ground truth enters this diagnostic and the grader only. The controller in the next table instead acts on its own evolving images on GPU.

| Estimator | Mean finger error in pixels | Center error in pixels | Angle error | Goal-relative center error in pixels | Goal-relative angle error |
| --- | ---: | ---: | ---: | ---: | ---: |
| Tempo | 0.129 | 0.092 | 0.614° | 0.132 | 0.252° |
| Edge | 0.110 | 0.062 | 0.586° | 0.092 | 0.170° |
| Lines | 0.202 | 0.060 | 0.153° | 0.091 | 0.245° |
| Blend | 0.110 | 0.062 | 0.169° | 0.092 | 0.154° |

[All nine readings](vision.json) include median, 95th percentile and maximum error by stream. A small absolute error can cancel against the same error in the goal. The smallest mean absolute angle error did not give the smallest goal-relative error.

## Closed-loop results

These 18,720 development runs reuse 2,080 starts in [two draws](../development/README.md). Fit 0 of Tempo finished 988 of 1,120 on draw A and 845 of 960 on draw B by move 25. Each variant gets the same images at reset and 384 scored paths per move. Decisions can change every subsequent image. Compute time can differ.

| Variant | A by 25 | B by 25 | Both by 25 | Won / lost vs Tempo | By 30 | By 40 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `baseline` | 988 | 845 | 1833 | 0 / 0 | 1979 | 2046 |
| `edge` | 980 | 846 | 1826 | 10 / 17 | 1977 | 2041 |
| `compass` | 977 | 841 | 1818 | 9 / 24 | 1972 | 2040 |
| `trim` | 986 | 841 | 1827 | 12 / 18 | 1976 | 2035 |
| `blend` | 988 | 842 | 1830 | 13 / 16 | 1971 | 2042 |
| `slopes` | 981 | 842 | 1823 | 11 / 21 | 1981 | 2045 |
| `soft` | 984 | 842 | 1826 | 12 / 19 | 1977 | 2044 |
| `hard` | 987 | 844 | 1831 | 0 / 2 | 1979 | 2043 |
| `lines` | 981 | 844 | 1825 | 11 / 19 | 1980 | 2046 |

The win and loss columns use the 25-command grade on paired starts. Later endpoints use the same path with an extension after move 25. In `summary.json` the separate `curve_vs_recovery` field pairs these paths with a controller that extends at 16. These comparisons are exploratory. Repeated use of these puzzles and selecting among many proposals can exaggerate gains.

The original mean center and orientation errors are already small compared with the goal tolerances of 8.75 pixels and 20°. Better measurements can still help at the margin. The blend gained 13 starts and lost 16. All versions kept the predictor trained on the older inputs. This experiment cannot say what retraining on the improved measurements would do.

## Reproduce

From the repository root the first command checks the tables alone. To verify the underlying trajectories use the second block with the [simulation dependencies](../../../docs/push-t-pro.md#2-prepare-a-linux-environment). Remove `--verify-only` and choose a fresh output directory to run the controller again on CUDA.

```bash
python -m experiments.tempo.extra_report fractional
```

```bash
python tools/artifacts.py fetch tempo-development tempo-pace tempo-models tempo-fractional
python -m experiments.tempo.extra_report fractional --root results
for draw in 572923 33460029; do
  python -m experiments.tempo.fractional_trial --draw "$draw" --verify-only baseline edge compass trim blend slopes soft hard lines
done
```

To repeat the pixel check on a CPU with the development trajectories above, use a fresh filename for the regenerated record.

```bash
python tools/artifacts.py fetch tempo-latency
python -m experiments.tempo.vision_audit
python -m experiments.tempo.vision_audit --generate --out scratch/vision-repeat.json
```
