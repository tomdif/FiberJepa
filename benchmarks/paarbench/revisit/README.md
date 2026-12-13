# Rectangle handling on the public PushObj draws

**Space solved 98.96% of Shift trials within 100 commands**, up from 89.11% for the original Orbit Rim controller. This was a replay on familiar samples, with one image per physical command and a known catalog of silhouettes. It measures a controller improvement. The matched network trained without the extra embedding loss scored 99.41%.

[Plan](protocol.md) · [Registration](lock.json) · [First hits and hashes](cases.csv) · [Scores at all 20 checkpoints](summary.json) · [Full traces](https://github.com/tomdif/FiberJepa/releases/download/research-v1/revisit.zip) · [New-source design](../turns/protocol.md)

## What changed

The old predictor represented a rectangle with two identical, overlapping boxes. For a bar or square, Space divides it into two adjacent halves, scales predicted turns and translations according to its dimensions, and leaves at least 15 commands between forced withdrawals. These are inference choices based on [practice errors](../turns/forecast.json). The environment geometry, action limits and hidden orientation grade stay fixed. No fresh network fitting was needed. The motion control uses the same changes with a previously trained network that omits future-embedding prediction.

| Shape | Space by 25 | Space by 100 | Motion control by 100 | Trials |
|---|---:|---:|---:|---:|
| Bar | 339 | 438 | 443 | 450 |
| Square | 284 | 448 | 449 | 450 |
| Small T | 444 | 450 | 450 | 450 |
| **Shift** | **1,067** | **1,336** | **1,342** | **1,350** |
| T | 447 | 449 | 448 | 450 |
| L | 440 | 445 | 444 | 450 |
| Z | 422 | 446 | 445 | 450 |
| Cross | 353 | 443 | 445 | 450 |
| **Regular** | **1,662** | **1,783** | **1,783** | **1,800** |

Each row includes three fits applied to 150 scheduled segments per shape. Shift has 450 scheduled draws across 411 unique source episodes. Space scored 443, 449 and 444 successes out of 450. The motion control scored 448, 449 and 445. Both solved 1,067/1,350 (79.04%) by 25. The bar accounted for 12 of Space's 14 remaining misses at 100.

## Where the gain came from

On Shift at 100, Space gained 138 and lost five successes versus Orbit Rim. The paired gain was **9.85 percentage points** with a descriptive 95% interval of **7.99 to 11.77**. By 25 the gain was 9.33 [7.18, 11.56]. Space's difference from its matched motion control at 100 was −0.44 [−1.04, 0.14], with seven wins and 13 losses. There is no clear evidence here that the embedding objective helped. We averaged across fits before resampling source episodes within shapes 20,000 times.

On all five shapes made of multiple rectangles, every command sequence and every frame digest for Space matched Orbit Rim. This includes the small T. All 6,300 new trajectories were replayed. Each initial and goal image matched its earlier counterpart. We can attribute the observed change to the interventions on single rectangles as a group. The [reserve comparison](../turns/protocol.md) separates the interventions on different source episodes.

The [upstream reference rows](../upstream.csv) have different observations, training data, models, planning schedules and compute. This is an independent evaluation using the public environment, target reconstruction and grading. The [adaptation experiments](../adapter-protocol.md) are the comparison on the benchmark's fixed solver.

## Reproduce

The two compact records are sufficient to recompute the reported effects. To check the detailed run logs as well, fetch their [manifest](../../artifacts/revisit.json). For full replay, follow the [Orbit setup](../orbit/README.md) and run the registered replay command.

```bash
python -m experiments.revisit.audit
python tools/artifacts.py fetch revisit
python -m experiments.revisit.audit --root results/revisit
```
