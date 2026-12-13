# PAARBench

How well does a controller that learned to move a T handle unfamiliar objects? We ran the released [Covered policy](../../fiber/posterior.py) on the targets and simulator from [PAARBench](https://github.com/ThomasWalker1/PAARBench/tree/0695d8e0649575ecc025a802a4ba0c9de0da4824). On the three held-out shapes it succeeded **25.04%** of the time. This exposes a large transfer gap.

There are two distinct experiments. The [controller protocol](frozen-protocol.md) allows our own predictor, proposals, budget and replanning schedule. We record the results here for comparison. Only the [adaptation protocol](adapter-protocol.md) uses the official method interface, planner, pretrained predictor and selection procedure. All measurements here are local. No leaderboard submission has been made.

## Online adaptation

[Fiber Response](response.md) reached **153 / 450 (34.00%)** on PushObj Shift with the upstream planner and a frozen predictor corrected using the current episode. The paired gain over the batched Frozen baseline was 4.00 points [0.48, 7.57]. The published AdaJEPA v2 result was 40.89%.

[Fiber Bridge](bridge.md) increased the Shift count to **181 / 450 (40.22%)** and reached **229 / 450 (50.89%)** on PushT. It solved more tasks than Frozen but had a larger median final error on joint failures. The [registered control](bridge.md#does-the-motion-feedback-help) solved 187 / 450 on Shift without mixing in the measured response. We include the [full benchmark metrics](frontier/bridge.json).

[Fiber Chart](chart.md) used optional training videos to correct predicted features with a measured estimate of the fingertip's motion. It reached **192 / 450 (42.67%)** on Shift, with a paired difference of +2.44 points [−0.80, 5.65] against Bridge. It did worse on PushT, down 6.67 points [−11.46, −1.95]. [Delta](delta.md) gained two completions against Chart on Shift, an inconclusive +0.44 [−2.25, 3.15]. On PushT it gained 46 for **245 / 450 (54.44%)**.

[Slope and its matched control](slope.md) test whether teaching the predictor which way to change a plan helps on Shift. Slope reached **193 / 450**. Continuing Delta training on the same batches without the added term reached **200 / 450**. The paired difference was −1.56 points [−4.07, +0.90].

## What if the same action moves the robot differently?

On two changes of dynamics in the [point-maze study](maze/README.md), Fiber Transport reached **246 / 300**. Disabling its action correction gave 232 / 300. The paired gain was 4.67 points (95% interval +0.67 to +9.00). Published AdaJEPA v2 reached 227 / 300 on those two settings and led Transport on the standard maze and on varied layouts.

## A controller for known outlines

[Space](revisit/README.md) changed how the controller predicts motion and recovers on bars and squares. On the familiar Shift draws this raised success from 89.11% to **98.96%** by command 100. The matched motion control scored **99.41%**. Both received an image after every action. In a separate [Branch test](branch/README.md), the controller saw one image every five commands. Predicting possible follow-ups gained 1.81 points by ten on 1,600 fresh regular starts. By 25 the gain was 0.08 points.

[Orbit](orbit/README.md) reached 89.11% on Shift and 99.06% on regular tasks over three fits. Trying visually identical angles improved Shift by 16.37 points [13.69, 19.04]. Dropping the future embedding loss scored 91.48% on Shift. This controller has a catalogue of all seven outlines, uses state supervision in training and replans from the image at every command.

On [1,350 unused source episodes](turns/README.md) Space improved from Orbit’s 89.09% to 98.81% by command 100. Its motion control reached 99.23%. The three changes added 248 successes from representing the rectangle as two halves, 97 from rescaling motion and 49 from giving the controller more time between withdrawals.

## Frozen controller

[Registered source, weights and targets](frozen-lock.json) · [Per-draw first hits](frozen-first.csv) · [Full statistics](frozen-results.json) · [Commands and checkpoint errors](https://github.com/tomdif/FiberJepa/releases/download/research-v1/paar-frozen.zip)

| PAARBench setting | Scheduled draws | Fiber fits 0, 42, 3072 | Fiber by 25 | Fiber by 100 | Published Frozen | Published AdaJEPA v2 |
| --- | ---: | --- | ---: | ---: | ---: | ---: |
| PushObj Shift | 450 | 109, 113, 116 | 207/1,350 | 338/1,350 (25.04%) | 135/450 (30.00%) | 184/450 (40.89%) |
| PushObj | 600 | 330, 334, 327 | 848/1,800 | 991/1,800 (55.06%) | 300/600 (50.00%) | 418/600 (69.67%) |

Each checkpoint tests pusher and block position jointly, together with orientation. The first hit at a multiple of five counts. This differs from the ten-step block-only hold in our [25-command transfer study](../replication/README.md). Here the policy gets new RGB frames only after 25 commands. The reference methods receive pusher measurements and can replan after five commands. Their resources and training also differ.

| Shape | Hits across three fits | Rate |
| --- | ---: | ---: |
| I | 81/450 | 18.00% |
| Small tee | 193/450 | 42.89% |
| Square | 64/450 | 14.22% |
| T | 447/450 | 99.33% |
| L | 390/450 | 86.67% |
| Z | 82/450 | 18.22% |
| Plus | 72/450 | 16.00% |

The regular score is driven by the two easiest shapes for this controller. The square and I expose an additional problem. A symmetric object can look identical at distinct angles, and this grader still checks the angle. These data cannot establish how much error that ambiguity causes.

### Paired differences

We extracted [eight sets of upstream first-hit records](upstream.csv) and matched them to [scheduled draws](segments.json). Frozen used a batched run and AdaJEPA v2 used episode isolation. We average the three Fiber outcomes per draw and resample whole source episodes within each shape 20,000 times, retaining repeated cases. Intervals are descriptive 95% percentiles, conditional on the listed shapes.

| Fiber minus baseline | PushObj Shift, percentage points | PushObj, percentage points |
| --- | ---: | ---: |
| Frozen | −4.96 [−10.04, +0.13] | +5.06 [+0.35, +9.78] |
| AdaJEPA v2 | −15.85 [−21.16, −10.52] | −14.61 [−18.82, −9.57] |

The three shifted shapes have 142 distinct segments each across their 150 draws. On regular PushObj, dropping all cases with a source episode also used for selection leaves 565 draws and 931 hits out of 1,695 fit-by-draw trials. The equally weighted differences by shape become +5.73 points against Frozen and −13.88 against AdaJEPA v2. Fiber's frozen controller received no tuning on either selection set. These comparisons cannot isolate an effect of the proposals or adaptation algorithm.

## Verify the results

Run in the Fiber checkout. The first two commands use only NumPy and repository files. The last two also check the command bytes, threshold decisions and image hashes from the 63 result files.

```bash
python -m experiments.paarbench.registry
python -m experiments.paarbench.analyze_frozen
python tools/artifacts.py fetch paar-frozen
python -m experiments.paarbench.analyze_frozen --traces results/paar_frozen
```

For a simulation replay, set up a separate Python 3.9 environment for PAARBench on Linux. Follow the [pinned installation and download guide](https://github.com/ThomasWalker1/PAARBench/blob/0695d8e0649575ecc025a802a4ba0c9de0da4824/README.md). Its targets and model files remain upstream. The controller runs in the Fiber environment. The [arena](../../experiments/paarbench/arena.py) exchanges RGB bytes and commands across the process boundary. Its original output uses `+`, while the portable archive spells that filename prefix `plus`.

```bash
git clone https://github.com/ThomasWalker1/PAARBench.git research/PAARBench
(
  cd research/PAARBench
  git checkout 0695d8e0649575ecc025a802a4ba0c9de0da4824
  uv sync --extra dev
  .venv/bin/python scripts/download_targets.py
)
python -m experiments.paarbench.registry --local
python -m experiments.paarbench.references
mkdir -p scratch/paar_replay
cp results/paar_frozen/*.json scratch/paar_replay/
for file in scratch/paar_replay/plus_e*.json; do
  mv "$file" "scratch/paar_replay/+_e${file##*/plus_e}"
done
python -m experiments.paarbench.frozen replay --out scratch/paar_replay
```

To regenerate the commands with the three checkpoints, run the following in a clean output directory. The simulation replays every action stream before saving it. The final check compares to the archived actions as well as the scores. GPU and library versions can affect exact numerical results.

```bash
python tools/artifacts.py fetch standard-models
python -m experiments.paarbench.frozen run --out scratch/paar_fresh
python -m experiments.paarbench.analyze_frozen --traces scratch/paar_fresh
```

See [credits and licensing](../../THIRD_PARTY.md) for PAARBench and its external materials.
