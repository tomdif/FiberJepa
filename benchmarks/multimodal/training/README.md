# How stable is training?

Each text file records the numeric progress lines from a complete run and its final model receipt. The associated CSV combines them with the [frozen optimizer summaries](../frozen) and effective ranks from the [test scores](../scores).

[Eleven-source training](shared.csv) · [Command representations](ordered.csv) · [Clipping controls](limits.csv) · [Temporal extension](temporal.csv)

| Original Small fit | GPU | Peak GiB | Median gradient norm | Maximum norm | 99th percentile weight change | Speech rank | CRIA predicted / target rank |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| [0](unified_s0.txt) | RTX PRO 6000 | 1.859 | 3.91 | 51.02 | 0.0951% | 14.34 | 15.59 / 16.70 |
| [42](unified_s42.txt) | A100 | 1.852 | 4.03 | 68.38 | 0.0939% | 13.72 | 15.70 / 16.56 |
| [3072](unified_s3072.txt) | A100 | 1.861 | 3.95 | 62.48 | 0.0904% | 13.85 | 16.31 / 17.20 |

Every one of the 79,872 updates in those three fits exceeded the norm threshold of 1. The optimizer never received the raw full gradient. The [threshold study](../limits.md) investigates how much that mattered. The model retained variation across spoken clips and across arm states. A single constant prediction would have effective rank one under this convention and would fail to distinguish the inputs.

## How to read the measurements

- **Gradient** is the norm before clipping. The optimizer is AdamW. The actual relative update is the Euclidean norm of the change to all parameters divided by their previous norm. Measure this on steps 1 and 16 and every 64 steps, giving 418 observations. The CSV reports fractions. The largest measured change need not be the largest over all steps.
- **Rank** is the exponential entropy of the normalized eigenvalues of the centered embedding covariance. Use text predicted from sound on Speech Commands, plus predicted and independently encoded arm state at horizon eight on CRIA. Count every evaluation row, even when rows are correlated. The inputs differ in variety, so compare ranks for the same query. Rank can also be high for random noise.
- **Memory** is the peak live tensor allocation recorded by PyTorch in the training process through the final update, in GiB. It includes the on-device training tensors and optimizer. CPU media staging, disk caches, CUDA context, unused reserved memory and other processes are outside this count.
- **Time** is cumulative wall time measured inside the training loop. Source preparation and final export happen outside it. The last line reports the number of sampled examples divided by this time. These runs shared accelerators. Use [isolated timing measurements](../timing.md) for inference comparison.
- **Loss** is the mean over the last 256 updates or all updates so far if fewer. The printed gradient is the value on the last step. Different objectives have different scales. Comparing final training losses across such objectives can mislead.

## Rebuild

The quick check works from a clean clone with dependencies installed. To also check the progress lines against each update, download the relevant training traces. This checks model identities, step counts, all reported losses and norms, elapsed time arithmetic and monotonic peak allocation. Elapsed time and allocator telemetry are observations from the original process. They cannot be reproduced exactly from the final weights.

```bash
python -m experiments.multimodal.stability shared ordered
python tools/artifacts.py fetch multimodal-shared multimodal-ordered
python -m experiments.multimodal.stability shared ordered --verify-traces
```
