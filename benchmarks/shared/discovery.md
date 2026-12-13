# What fixed the missing pushes?

A fingertip can reach its destination while the object ends up in the wrong place. On [seven of eight additional misses](README.md#what-went-wrong) in the first pooled experiment, the tip was within 10 units of the target after 25 commands. The block had moved too little or turned the wrong way. We added a learned forecast of object motion to the path score, proposed ways to reach the object from different sides, and let the controller correct persistent errors late in the trial. The [same policy](policy.md) runs on all four tasks.

[Every result](discovery.csv) · [Each setting and first success](discovery.jsonl) · [Fixed-candidate diagnostic](fixed-bank.json) · [Audit](../../experiments/shared/discovery.py) · [Raw actions and fitted components](https://github.com/tomdif/FiberJepa/releases/download/research-v1/shared-discovery.zip) · [Checksums](../artifacts/shared-discovery.json)

## What we used to choose the policy

These are **development data**, all with training seed 0. We tried 188 combinations of task, panel, model, settings and history, giving 33,536 rollouts on repeated cases. The primary policy is `offset`. Its global, attention and local modules share a single deployed checkpoint. No per-task substitution is allowed.

| Start with zero action history | Previous `paths` | New by 25 | New by 50 |
| --- | ---: | ---: | ---: |
| Four validation tasks, 64 each | 247 / 256 | 254 / 256 | **256 / 256** |
| PushT, later archive episodes | 172 / 256 | 253 / 256 | **254 / 256** |
| PushT, generated contact problems | 60 / 256 | 247 / 256 | **250 / 256** |
| Reacher, additional random goals | 127 / 128 | 126 / 128 | **128 / 128** |
| Reacher, difficult elbow angles | 101 / 128 | 92 / 128 | **128 / 128** |

The first column of scores uses 50 commands. The first row is from the [matched global model](base.md). The first pooled experiment in the introduction used different training episodes. These counts cannot be added to an independent test score. [Original reset reuse](families.md) matters especially for PushT. A recorded episode can begin from the same arrangement as another episode, even when their evaluation frames differ.

## Which part mattered?

First, freeze the [original 41 proposals](../../experiments/shared/routes.py) on 64 PushT validation cases. Execute every proposal once with no feedback, then ask how well the scorers select among them. The inverse proposal solved 57 cases. The global predictor picked a success 54 times. The regional score did so 58 times and the version without a future-code target did so 59 times. At least one proposal worked on 62 of the 64 cases. This last figure uses simulator outcomes and is an unattainable selection oracle unless a scorer always picks correctly. The experiment holds proposals constant. The policy used for deployment generates more proposals and replans.

Next, use the [same 225 forecasts per decision](../../experiments/shared/settings.py) on two distinct PushT panels. The `arc` variant has the same search as `offset` with the two late error corrections disabled. The following rows change one part of `arc` at a time.

| Variant | Later archive / 256 | [Generated](arrangements/README.md) / 256 |
| --- | ---: | ---: |
| `arc` | 254 | 250 |
| Remove predicted object motion from ranking | 179 | 53 |
| Only smooth alternatives in the first round | 254 | 213 |
| Do not carry over the previous path | 254 | 248 |
| Let the 80 approach paths change the summed commands | 254 | 249 |

The learned local forecast had the largest effect. Targeted approaches helped where the block had to move deliberately. These comparisons leave the region measurements and calibration active. They do not isolate the joint embedding loss. Relaxing the constraint on 80 candidates barely changed the result. This does not establish that the equal-sum construction itself improved control. On generated cases, the new policy solved 62 translations, 64 rotations, 60 returns and 64 avoidance tasks out of 64 each. With zero pre-start history the locally adapted [INTACT E5](peer.md) actor solved 17 of 256 on this in-house generator. Its data, architecture and inference cost differ.

On the hard arm cases we require the recorded goal's absolute second angle to exceed 2.845 radians. This selection uses simulator state only in the evaluator. Without the late corrections the controller solved 95 of 128. With them it solved 128, but only 92 within 25 moves. The earlier `paths` controller already solved 100 by 25. **Recovery after the first deadline explains the improvement on this panel.** Difficult targets were deliberately oversampled.

## Audit

Each row of `discovery.jsonl` is a file path, the complete recorded configuration and an ordered list of `[row, episode, start, first_hit]`. A zero means no success within 50 commands. The CSV includes the cumulative count at each deadline, and counts misses as 50 in mean command cost. Some earlier records predate later optional configuration fields. The raw archive preserves their original metadata. `fixed-bank.json` contains outcomes for every candidate and the index selected by each scorer.

```bash
python -m experiments.shared.discovery
python tools/artifacts.py fetch shared-discovery
python -m experiments.shared.discovery --raw results/shared
```

The first command checks draws, checkpoint identities, and summaries using the compact files. The last command also checks the archive records, action lengths, padding, bounds for Fiber, hashes, path sums and first-hit selections. To reproduce simulations see [training](policy.md#reproduce-a-fit), [case generation](arrangements/README.md) and the [runners](../../experiments/shared). The original four validation comparisons also appear in [base.csv](base.csv). Separate results for the larger model that used simulator interventions should not be pooled with these.
