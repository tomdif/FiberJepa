# Following a turn with a curved push

Keeping most of the search and replacing 32 programmed options with curves gave the highest [practice score](design.md) across both camera rates. This replaced slots 34 through 65 when counting from one. The model still uses all 64 learned options and 641 forecasts at every replan. The original score and the three frozen fits stayed the same. A curve can maintain leverage as the object rotates, but only the learned model predicts whether contact will occur.

[Design before evaluation](https://github.com/tomdif/FiberJepa/tree/52401df/benchmarks/shared/curves) · [Code](../../../fiber/swept.py) · [First hits](practice.csv) · [All 12 settings](practice.json) · [Action logs and replay receipts](https://github.com/tomdif/FiberJepa/releases/download/research-v1/unified-curves.zip)

## Where the change helped

Each row pools 1,152 practice attempts on 128 archive and 256 generated goals across three fits. The selection rule weights the two sources equally. These counts give each attempt equal weight. All 2,304 first-hit times in the control reproduced the previous [pose screen](../uncertainty/README.md).

| Moves per image | Options | By 25 | By 50 | By 90 | Mean moves¹ |
| ---: | --- | ---: | ---: | ---: | ---: |
| 5 | Previous set | 819 | 978 | 1,099 | 37.36 |
| 5 | Replace 32 | 817 | 1,003 | 1,113 | 36.59 |
| 10 | Previous set | 747 | 760 | 1,073 | 45.82 |
| 10 | Replace 32 | 746 | 754 | 1,079 | 45.78 |

¹ Failures cost 90. The larger-radius setting got 1,090 by 90 with ten-move feedback but only 1,103 at the faster rate. The single selected setting covers both rates. It gave up two early solutions at the faster rate and one at the slower rate.

On the generated turns with return, the selected change took the five-move count from 166 to 176 out of 192. With ten-move feedback it slipped from 162 to 160. The latter policy gained mainly on turns that finish far away, where it moved from 161 to 172. These are differences on practice draws, including the set that motivated the change.

## Reproduce

```bash
python -m experiments.shared.curves report
python tools/artifacts.py fetch unified-curves
python -m experiments.shared.curves report --raw results/shared/curves
```

In the training environment with the archive and generated practice inputs, `python -m experiments.shared.curves replay` repeats the physics and `python -m experiments.shared.curves run --raw results/new-curves` creates a new log. The [independent actuator study](../response/protocol.md) keeps its original paths.
