# Fiber-JEPA Tempo

On [9,600 new simulated puzzles](results.md) with three fits, Tempo finished **25,217 of 28,800 attempts (87.56%)** by command 25. Contour finished 74.57%. The [registered protocol](protocol.md) gives the fingertip 16 moves to get the part into place and nine more to stay there. [Replay the runs offline](https://github.com/tomdif/FiberJepa/releases/download/research-v1/Fiber-JEPA-tempo.html).

[Controller](../../fiber/tempo/controller.py) · [Training and evaluation](../../experiments/tempo/) · [Model and code hashes](lock.json) · [Geometry and cameras](settings.json) · [Starts and goals](cases.csv)

The [development analysis](development/README.md) shows where the 25 commands run out, which missed starts admit a hindsight repair and how extra time changes the outcome. We used those puzzles to choose the system. [Another 33,280 exploratory attempts](followup/README.md) tested tighter timing models, alternative contact routes and triple the search effort on the same development puzzles. A [simulator search on every miss](boundary/README.md) found legal paths on 36 of 132 at 25 commands and 127 at 30, with access to hidden states and previous attempts.

[All 247 development misses with fit 0](deadline/README.md) missed the entry deadline at move 16. Only eight came within 10% of both tolerances.

[Fresh searches](boundary/beam.md) found two more legal paths at 25 commands and showed how fragile a corner escape could be. A [timing study](pacing/README.md) compares preserving the 25-command target with easing it on the fly when the time model predicts trouble.

A [follow-up on late recovery](grace/README.md) kept 1,833 strict finishes and raised the 30-move count to 2,041 / 2,080 on development starts. Its two losses against Recovery both slipped out during a hold. A [direction-sensitive brake](brake/README.md) recovered both. A [conservative early switch](backup/README.md) raised the 30-move count to 2,051 with the same strict successes. On [128 fresh pairs](extensions/README.md), the early switch reached **87.14% by 25**, **99.16% by 30** and **99.88% by 40**. The primary comparison of braking rules by 30 was inconclusive.

A [new timing confirmation](clock/protocol.md) reserves 6,400 fresh puzzles to compare the early switch with the same controller without that option. The primary budget is 30.

A [check of image quality](fractional/README.md) cut mean orientation error from 0.614° to 0.169° over 3,000 frames. On 2,080 starts this change gained 13 finishes by move 25 and lost 16.

[Correcting rotation about the fingertip](swivel/README.md) improved motion predictions on recorded pushes. On 2,080 development starts that correction recovered 11 earlier misses and lost 22 previous successes.

[Querying the time estimate around predicted contact](lookahead/README.md) gave at most 1,830 finishes by move 25 across the two development draws, against 1,833 for the original clock.

[Learned subgoals](knots/README.md) mark first movement, half travel and arrival. They yield 1,831 strict successes out of 2,080, compared with 1,836 for evenly spaced marks and 1,833 for the unchanged controller.

[Different contact routes](diversity/README.md) showed why counting rescued starts alone can mislead. The largest diversity bonus won 17 cases and lost 17 against unchanged Tempo.

[Echo](echo/README.md) uses consistency between two predictions to rerank the best 40 proposals. Its one-step penalty gained eight successes and lost fourteen.

[Alternative aim points](goalset/README.md) gave the proposal network a choice of closer, farther or sideways targets. A mixture broke even with 16 wins and 16 losses by move 25.

[Local corrections](secant/README.md) use the first forecast round to fit a steering rule for the second. The version using the contact code gained 11 starts and lost 13.

[Shifting a contact sideways](rail/README.md) uses the spare capacity in one coordinate without changing the other. It gained nine and lost 15 by the strict deadline.

The [corner study](corners/README.md) asks how to slide a wedged object far enough to get a fingertip underneath it. On fresh L-shaped pieces against two walls, immediate Sweep finished 97.36% by move 80 compared with 82.45% for Ratchet. It finished just 1.20% by move 25. [Replay all 40,000 paths](https://github.com/tomdif/FiberJepa/releases/download/research-v1/Fiber-JEPA-corners.html), including 1,600 development paths. A [reproducibility note](recheck.md) covers a temporary working tree change and a fresh rerun of 3,440 corner and extension trials.

[Learning from eight attempts on the same image](tournament/README.md) compares new proposal and ranking networks trained on 196,608 short practice attempts. The auxiliary losses improved prediction of future contact features, with little benefit for choosing a timely opening on validation starts.

A [learned way to rank the same candidates](select/README.md) changed which starts succeeded. In 24,960 development trials the best variant recovered 12 misses and lost 12 other starts.

In [16,640 feedback trials](rally/README.md), none of eight uses of the speed tags improved the pooled strict result on development starts. [Changing just the first search](opening/README.md) gained 16 and lost 12. Only two gains involved earlier visible movement at a two-unit threshold.

[Planning for the first useful touch](impact/README.md) recovered 17 strict finishes and lost 12 on two development draws with the same candidate budget.

## Plan a push on CPU

The [performance table](../performance/README.md) compares model sizes and measured delays. The [CPU timing report](latency/README.md) gives a one-thread option, command parity and tail delays on 3,000 frames. Pass `--trace` to the example below to try it. The optional `--skip-braked` flag omits unused searches while all rows are braking.

After [installation](../../README.md#try-it-on-cpu), try the trained controller with the same two images used by [Contour](../contour/README.md). The goal and start are RGB images in the repository. This example needs no simulator.

```bash
python -m pip install -e '.[contour]'
python tools/artifacts.py fetch tempo-models
python -m examples.tempo
```

For this example, fit 0 returns a relative command of about (−1.00, +0.27). The controller expects one image per scene in a fixed batch order. Call `reset` once with the goals and `act` with the latest observation after every move. Supply RGB bytes of shape `[batch,224,224,3]`. Only the first action of a proposed sequence goes to the robot.

## Run the comparison

The strict experiment compares twenty arms with three model fits each. Separate continuations measure recovery when time is extended. The preflight checks the portable RGB interface and the locked benchmark against earlier engineering cases only.

Use the [Linux simulation environment](../../docs/push-t-pro.md#2-prepare-a-linux-environment). The [21 models](../artifacts/tempo-models.json), [teacher weights](../artifacts/tempo-teachers.json) and [practice data](../artifacts/tempo-practice.json) have individual file hashes. The three [additional collections](../artifacts/tempo-additional.json) are exploratory and excluded from the registered study.

```bash
source scripts/pro_env.sh
python -m pip install -r requirements/contour.txt
python tools/fetch_pro.py
python tools/artifacts.py fetch contour-models contour-play tempo-models tempo-teachers tempo-practice
python -m experiments.tempo.preflight
python -m experiments.tempo.run run --root results/my-tempo
python -m experiments.tempo.run replay --root results/my-tempo
```

Use a fresh directory for a new run. A restart verifies completed records and resumes the remaining cells. Replay checks every simulated state exactly. Device and library changes can affect numerical agreement.

## Train from practice

Use a separate checkout with the simulation environment active. Fetch the practice records and fit all 21 models with the following commands. Keep the original evaluation checkout separate because the registered evaluator requires the released SHA-256 digests. Repeated training can give different weights.

```bash
python tools/artifacts.py fetch tempo-practice
mkdir -p models/school
for seed in 0 42 3072
do
  python -m experiments.contour.train --name saturated --mixed saturated --seed "$seed"
  python -m experiments.contour.train --name nocode --mixed saturated --no-match --seed "$seed"
  python -m experiments.tempo.learn time --seed "$seed" --steps 9200 --shards round1 edge round2 --out models/school
  python -m experiments.tempo.learn inverse --seed "$seed" --steps 24000 --shards round1 edge round2 --out models/school
  python -m experiments.tempo.adapt aimed --seed "$seed" --weight 0.65
  python -m experiments.tempo.adapt refit --seed "$seed"
  python -m experiments.tempo.adapt poseonly --seed "$seed" --no-match
done
```

To regenerate practice instead of downloading it, substitute the following block for `fetch tempo-practice`. It starts with the [Contour teacher](../contour/README.md), then uses two first-generation networks and the seed 0 fast-play model to collect three more sets of pushes. Skip the second training of `saturated` for seed 0. The replay grades and the hindsight repairs described in the protocol supply no training targets.

```bash
python tools/artifacts.py fetch contour-models
python -m experiments.tempo.play
python -m experiments.contour.train --name saturated --mixed saturated --seed 0
python -m experiments.tempo.practice
python -m experiments.tempo.learn time
python -m experiments.tempo.learn inverse
python -m experiments.tempo.curriculum round1 edge round2
```
