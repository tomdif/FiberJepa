# Does Unified keep the short-task skills?

**Unified recovered 94 earlier misses and lost 75 earlier successes by command 50.** By command 25, it gained 124 and lost 132. The main gains of the [long-horizon experiment](README.md) therefore come with little overall change on the shorter tasks. There is a specific weakness on pushes that require the fingertip to return.

[Registered regression check](protocol.md#regression-check-on-shorter-tasks) · [Three fits on 5,376 cases](short.csv) · [Every deadline and paired change](short.json) · [16,128 action sequences and replay receipts](https://github.com/tomdif/FiberJepa/releases/download/research-v1/unified-short.zip) · [Checksums](../../artifacts/unified-short.json) · [Original comparison](../confirmation/results.md)

## Identical cases with a larger search

The new controller receives RGB and its own requests. One checkpoint per fit covers all four environments. The trial starts with no prior commands. An image arrives every five commands. The first native success stops the trial. Shared uses 225 forecasts per decision. Unified uses 641, adds a learned proposal distribution and incorporates route planning. Each attempt passed a fresh action replay. This is a descriptive check of the [original Unified policy](../unified.md). Later investigations of contact prediction and calibration use their own ledgers.

| Group | Attempts | Shared by 25 | Unified by 25 | Shared by 50 | Unified by 50 | Gains / losses by 50 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Reserved, four tasks | 768 | 758 | 760 | 763 | 766 | 4 / 1 |
| Later PushT | 6,144 | 6,043 | 6,049 | 6,075 | 6,080 | 28 / 23 |
| Generated PushT | 3,072 | 2,982 | 2,967 | 3,002 | 3,013 | 62 / 51 |
| Reacher | 3,072 | 2,628 | 2,627 | 3,034 | 3,034 | 0 / 0 |
| Cube | 3,072 | 3,071 | 3,071 | 3,071 | 3,071 | 0 / 0 |
| **Scheduled mix** | **16,128** | **15,482** | **15,474** | **15,945** | **15,964** | **94 / 75** |

The scheduled mix weights each attempt equally. It gives the later PushT sample eight times the weight of the four reserved panels together. Multiple fits see the same cases. These totals describe the run and are unsuitable as a cross-benchmark rank. All overlap caveats in the [original protocol](../confirmation/README.md) still apply. The reserved subset alone was 766 of 768. Both misses occurred on PushT.

## Where do the extra misses occur?

| PushT subset | Attempts | Shared by 25 | Unified by 25 | Shared by 50 | Unified by 50 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Later episodes with unseen resets | 960 | 940 | 929 | 945 | 937 |
| Generated translation | 768 | 728 | 746 | 732 | 754 |
| Generated rotation | 768 | 755 | 750 | 756 | 757 |
| Generated return | 768 | 731 | 703 | 746 | 734 |
| Generated avoidance | 768 | 768 | 768 | 768 | 768 |

The unseen-reset subset comes from 23 families. It accounts for 9 losses and one gain by 50. On generated returns, 28 fewer attempts finished by 25, with 12 fewer by 50. The improvement on translation masked the remaining return deficit. The [harder turning test](../turn_return/README.md) and [new contact training](../hindsight/README.md) examine this difficulty separately. None of these comparisons changes the eight registered Shared decisions.

## Reproduction

```bash
python -m experiments.shared.short_unified_report
python tools/artifacts.py fetch unified-short
python -m experiments.shared.short_unified_report --raw results/shared/transfer-short
```

With the [original simulators and input data](../confirmation/README.md#reproducibility), restore the [Unified weights](../unified.md), then run `python -m experiments.shared.transfer_short verify` to replay the new records. For a fresh collection use `python -m experiments.shared.transfer_short run --dest scratch/repeat-short`.
