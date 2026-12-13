# Does the opening push leave a useful next move?

A pusher can get close to its goal and still leave the robot on the wrong side of the object. Branch estimates what a second planner can achieve after the first five controls. This experiment asks whether that information changes real choices in PAARBench simulation, when the first push and the first chance to recover must fit into ten commands.

[Training trees](practice.json) · [Choice validation](validation.json) · [Source identities](panel.json) · [Controller](../../../experiments/branch/policy.py) · [Opening](../../../experiments/branch/opening.py) · [Evaluation](../../../experiments/branch/results.py)

## Information available before this test

This is a prospective test on new evaluation sources, designed after looking at practice scores. We already know the public benchmark scores of other controllers. We know that misjudging a hidden turn of a visually symmetric shape can change the grade. We chose the question and horizon after seeing the following evidence.

* All five original selectors were developed using optional PAARBench training data. The three fitted embeddings selected a successful start and continuation 7,004 times out of 8,640 validation choices, against 6,813 for the proposal score and 6,958 for a direct pairwise predictor. These are 2,880 training-distribution problems with three fits. Goals were derived from recordings with a symmetry adjustment and observation noise. The validation check executes the bank’s top continuation.
* Live practice consists of seed 0 on T, L, Z and +, plus the first 50 bar and square practice cases from the earlier [rectangle study](../turns/protocol.md). Using the embedding at **every** decision scored 202/300 by command 10 versus 189 for the original bank. By 25 this was 238 versus 239. By 100 it was 280 versus 289. We examined some late misses. The direct, motion, single, combined and narrower controls and several opening-only policies were also run on these same practice cases. For example, the opening embedding scored 201 by ten and 288 by 100. Repeated direct ranking reached 248 by 25. The practice runs started before registration and can finish while the new test runs. We use none of those sources as fresh evidence.
* This prompted an explicit opening-only test and two further controls. The original direct predictors and the embedding used different score functions. The new `point` control learns the same three quantities that the embedding score reads at the exact goal. Its loss function, training schedule and inference weights match the embedding’s. The `instant` control has no second move as a target. No claim that the ten-command endpoint was selected in advance of the pilot is intended.

## Fixed controller and sensing

Use [PAARBench revision 0695d8e](https://github.com/ThomasWalker1/PAARBench/tree/0695d8e0649575ecc025a802a4ba0c9de0da4824). Reconstruct every goal by replaying the supplied 25 actions under the target’s seed. Inputs to the controller are initial and goal RGB images, then one current image per five moves. Neither the target commands, object state, task identifier, grade nor termination flag is sent. Test execution commits five bounded 2D commands at once. Every case runs all 100, even after hitting the goal. Record the first checkpoint with joint fingertip and object-origin distance below 20 board units **and** wrapped angle error below 20 degrees. Time zero is ineligible. No extra settling time, rotational equivalence or relaxed scoring.

All versions use the [same visual tracker](../../../fiber/orbit/vision.py), a seven-shape catalog, the supervised Orbit motion model at seed 0 and the same two gains and split for a single rectangular silhouette. The controller estimates velocity from the action history. A predicted orientation helps resolve the next image's symmetry. When the observed pose appears successful, the shared policy can try a visually equivalent turn, paying the full cost in commands. The simulator compares the actual hidden angle in all cases.

Generate 192 paths twice over ten steps, refining twelve elite plans after the first round. Keep eight diverse forecasts, masking all but the first of any exact duplicate action prefixes. Choose a first five-command move. No warm start or additional rollouts at execution. Reset the RNG to 473239 for each 50-case batch. At the same observations, all selectors see the same plans. Each method observes the consequences of its own actions. Hash all opening candidates before scoring and check equality across all fits and methods. The test also checks the first five chosen actions whenever both versions of a selector are present.

## Arms and panels

An `open_` prefix applies the learned selector **only to the first observation**. Every subsequent choice uses the original bank score. Other versions rerank after each new image. Fit indices are 0, 42 and 3072 for the selector only. All training hyperparameters, batch identities, choice counts and network sizes match. The score-only bank uses a single fixed model and its one trajectory per episode is shared across fit comparisons.

| Arm | What the selector learns |
|---|---|
| `bank` | No reranking. Select the best motion forecast under the proposal cost |
| `open_motion` | Correct only the immediate hand and object motion |
| `open_instant` | Correct motion and predict proximity after five moves |
| `open_point`, `point` | Correct motion and predict proximity now, plus mean and best proximity across possible continuations at the nominal target |
| `open_single` | Direct success and smooth values, including the chance of a successful follow-up |
| `open_direct`, `direct` | Same direct targets plus a within-start loss on utility differences |
| `open_branch` | Direct and pair losses plus predicting the future embedding |
| `open_embed`, `embed` | Correct motion and predict an embedding of the immediate and reachable future in a neighborhood of the goal |

**Fresh.** Exclude complete source episodes used in the original 0, 100, 200 and 300 cohorts and all earlier rectangle practice and reserve episodes. Sample one segment per remaining selected source, without replacement, in the published order. T, L, Z and + contribute 400 starts each. The shifted I, small tee and square contribute 50 each. These shapes are absent from the fitting set and present in the silhouette catalog. Use all eleven arms. The [schedule](../../../experiments/branch/study.py) gives 31 runs on each of 1,750 starts or 54,250 episodes. Test the 1,600 regular starts as the primary group. The smaller Shift group is descriptive.

**Public.** Separately run `bank`, `open_embed`, `open_point`, `open_direct` and `embed` on the original 600 regular and 450 Shift draws, for 13,650 episodes. Reuse PAARBench’s [recorded baseline](../upstream.csv) for AdaJEPA v2. Check source IDs, offsets and both image hashes against [earlier runs](../frozen-first.csv). Some episodes repeat. The public samples are familiar and each comparison here is descriptive. Training, image processing, search and compute differ from the upstream adaptation track. These are independent controller results, with no planned leaderboard submission.

## Analysis and decision

1. Publish the design and hashes of code, source draws, training receipts and all weights before opening evaluation. Monitor only progress and errors on the two registered studies. Keep every completed cell. On interruption restart an unfinished batch from the same reset. Require the simulator to reproduce all actions’ consequences, frame hashes and grades before writing a completed batch. Verify all release checksums again at analysis.
2. The three primary contrasts are `open_embed` minus `bank`, `open_direct` and `open_point` on **regular fresh success by 10**. A gain over the bank establishes better selection than the proposal rule. A gain over the direct ranker tests an alternative training objective. A gain over `open_point` asks whether predicting the wider field beats training at the nominal goal alone. The target and compression change together.
3. Compute the paired success difference per start, averaging the three fits within each draw. Resample complete source episodes 40,000 times within each shape with replacement (PCG64, seed 28739405), grouping identical episode contributions for speed. Keep repeated draws from a source together. Average the four shape rates equally. Use two-sided 98⅓% percentile intervals (Bonferroni over three). To support the full opening claim require **all three** lower endpoints above zero and at least **+2.00 percentage points** versus the bank. The margin is our practical threshold. Intervals are conditional on these shapes, fits, learned dynamics and planner randomness.
4. Report all scores and curves, including by 25 and 100, sensitivity across fits, gains and losses and descriptive 95% paired intervals for the additional comparisons specified in [the analysis](../../../experiments/branch/results.py). A gain by ten alone cannot support a claim about finishing more tasks by 25, external model superiority, unfamiliar hardware or general robot competence.
