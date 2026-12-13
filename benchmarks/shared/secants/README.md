# Do small differences between predicted outcomes help steer a push?

**Keep the original refinement.** On [practice goals](design.md), it solved more cases within 25 commands than any of the seven alternatives at both camera rates. The best alternative recovered ten additional cases by command 90 with frequent feedback, but lost eight at the slower rate. The [independent comparison](../combined/protocol.md) retains the middle setting as an experimental control.

[Design before practice](https://github.com/tomdif/FiberJepa/tree/38b1afe/benchmarks/shared/secants) · [Search implementation](../../../fiber/secants.py) · [First hits](practice.csv) · [Every deadline and group](practice.json) · [18,432 action tapes and replay receipts](https://github.com/tomdif/FiberJepa/releases/download/research-v1/unified-secants.zip)

## Same forecasts, different paths

Each setting uses the same [training examples](../hindsight/README.md), 32 curved approaches, 641 forecasts and pose checks. A change to the paths in the second and third rounds uses small differences in the predicted final pose to estimate a useful direction. The reverse condition negates that change. Each column counts successes in 1,152 runs across three fits and 384 goals. The score gives equal weight to both sources, combining results at commands 25, 50 and 90 across both camera rates.

| Setting | 5 moves between images, by 25 | By 90 | 10 moves between images, by 25 | By 90 | Score |
| --- | ---: | ---: | ---: | ---: | ---: |
| Original | **880** | 1,109 | **795** | **1,097** | **18,723** |
| Two groups | 876 | 1,111 | 787 | 1,096 | 18,678 |
| Four groups | 863 | 1,100 | 783 | 1,076 | 18,438 |
| Six groups | 872 | 1,107 | 775 | 1,076 | 18,510 |
| Local | 872 | 1,111 | 778 | 1,074 | 18,527 |
| Far | 868 | **1,119** | 793 | 1,089 | 18,684 |
| Mixed with noise | 860 | 1,106 | 779 | 1,087 | 18,531 |
| Reverse | 863 | 1,110 | 787 | 1,072 | 18,554 |

Reversing the direction outscored four groups with the intended direction. This check gives little reason to trust this estimate for choosing new pushes. None of these reused goals estimates generalization. The control reproduced all 2,304 first hits from the previous screen.

## Check the result

```bash
python -m experiments.shared.secant_bench report
python tools/artifacts.py fetch unified-secants
python -m experiments.shared.secant_bench report --raw results/shared/secants
```

Use `python -m experiments.shared.secant_bench replay` in the simulation environment for a second physics pass. The study used the CPU implementation. An optional CUDA graph check exposed an unsupported copy of a tuple during capture. The GPU path now constructs those constants on the device. This leaves the CPU arithmetic used above unchanged.
