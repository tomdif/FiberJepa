# Can the same predictor connect real instructions to motion?

A successful forecast on an arm trajectory can coexist with very weak [instruction retrieval](droid-words.md). Can one set of weights identify a task from the motion of a real robot and use the instruction to predict how it ends? Introduce a thirteenth training source, Berkeley [BridgeData V2](https://rail-berkeley.github.io/bridgedata/), while retaining the earlier sensor, image, speech and language workloads.

The pilot training code and source digests refer to [revision afc3c39](https://github.com/tomdif/FiberJepa/tree/afc3c39). Use that revision in a separate worktree for training and current code to verify results.

## What the network sees

At 5 Hz take eight frames spread from start to finish, the corresponding camera at the wrist where available and the last 48 measured states, left-padded when necessary. A state has seven coordinates. Standardize them using all state samples from eligible training demonstrations. Keep per-image times in the original sample units and mask blank frames. If all RGB channels across the entire image span two or fewer byte values, treat the frame as missing. This checks recorded signal quality. It cannot establish whether the camera is usefully placed.

Use the [same normalized text](../../experiments/multimodal/droid_words.py) as the DROID language study, with lower-case letters and digits separated by single spaces, encoded as UTF-8 in blocks of 96 bytes. The same three sensor adapters, shared scene slots and predictor available to the earlier model handle these clips. There is no learned Bridge-specific output. No date, row index, task identifier or recorded control enters the predictor. No image and text are concatenated when predicting the instruction.

[Source checksums](bridge_sources.json) · [Conversion record](bridge.json) · [Cross-source text audit](bridge_overlap.json) · [Attribution](../../THIRD_PARTY.md)

## Partition before fitting

Start from [this specific version of the Berkeley conversion](https://huggingface.co/datasets/ember-lab-berkeley/bridge_v2/tree/e52a7cfa7d9acdc6cf7a4ef630c403f78ed743e2). The [converter](../../experiments/multimodal/bridge_data.py) checks 50,418 episode boundaries and 1,801,162 samples. It verifies both video timelines, each decoded timestamp and the assignment of every row to an episode and a single sentence. Exclude 6,610 episodes with no usable sentence and 23 additional episodes with fewer than 11 samples. The full archive contains other views and annotations outside this protocol.

Group by exact recording date and time. Use the first eight bytes of SHA-256 of `bridge1/` followed by this string, in big-endian order, modulo 1,000. Values 0 through 34 select development, 35 through 69 select test, and the remainder select training. Check that no episode or session crosses partitions. A split by session can still share rooms, objects and phrases.

| Partition | Sessions | Demonstrations | Distinct sentences | Missing wrist view | Demonstrations with unseen sentence |
| --- | ---: | ---: | ---: | ---: | ---: |
| Train | 2,037 | 40,702 | 20,048 | 22,278 | — |
| Development | 72 | 1,314 | 786 | 789 | 711 |
| Test | 93 | 1,769 | 1,155 | 1,127 | 967 |

Among 913 novel test sentences, 863 contain only words in the Bridge training vocabulary. The overlap audit also checks the earlier speech label, LIBERO label and SpokenCOCO training lists. It finds no exact matches to the Bridge test gallery in these earlier lists. In the separate DROID test gallery, 9 of 752 normalized sentences match Bridge training text. Any result after this new training stage must account for that overlap. The audit does not test paraphrases.

## First experiments on development data

Start at update 4,096 of the [caption continuation](continuation.md) from seed 0. This is also the parent of the [caption loss comparison](concepts.md). Keep one network and all 4,436,016 parameters trainable. Compare three runs of 3,120 updates. Every step revisits a batch of 128 from the original distribution and adds 64 demonstrations with distinct normalized instructions. Every other step includes the original photo, speech and text objective on 256 images. No extra word loss, goal practice, numeric temporal transform or new sensor path enters these three runs. Reset AdamW, use the same peak learning rate of 0.0002, project opposing gradients at each addition and clip the final norm at one.

| Fit | Demonstrations | Extra predictions |
| --- | --- | --- |
| `ground_plain` | Sample recordings uniformly, rejecting duplicate text in a batch | None |
| `ground_grouped` | Propose groups of up to four from one session before sampling the next anchor | None |
| `ground_future` | Same recorded groups and augmentation as `ground_grouped` | Last camera embedding, arm embedding and numeric arm state, with and without a cue |

All three [objectives](../../experiments/multimodal/bridge_objective.py) predict the text from primary images and separately from a mixture of available sensors. They also predict a primary image sequence embedding from the independent instruction. Average the three symmetric matching losses and add 0.125 times each direct sensor-to-text alignment loss. Perturb brightness and contrast consistently through a clip and randomly drop streams for the mixed prediction. Keep measurements when no camera is visible.

For the future objective, move the forecast origin **eight samples before the end** and remove every later state and image. The last image and last state are encoded independently. Use their two matching losses averaged together, plus smooth L1 on standardized final coordinates, averaged over passive and instruction-conditioned queries. Multiply this term by 0.5. A supplied instruction may be retrospective. A gain measures the usefulness of that information conditional on the same recorded prefix. It does not imply execution of a command, accuracy under a different action or successful hardware control.

### Decision rule

Use the last update. The primary development measure is top-one retrieval of the correct instruction from the full gallery using all available sensors. Compare grouped to plain sampling. Also compare conditioned and passive state errors against grouped training and against holding the last reading fixed. Check the new-sentence subset and paired decisions within each session. Report the effect of removing views, the effect of reversing the sequence and the earlier caption panel. Treat all development comparisons as exploratory.

Use future prediction in a longer study if it improves prefix forecasting without a clear loss of instruction matching. Prefer the simpler sampling rule for indistinguishable results. Keep the test sessions out of all three development runs. A later full model needs its own locked comparison against its parent and a control that repeats training without new demonstrations.

### Pilot results on the 72 development sessions

| Starting point or fit | Rank 1, all | Rank 1, new sentence | Exact sentence in training | Assign two clips | State, no cue | State, text cue | State, wrong text |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `partial4096` | 0.08% | 0.14% | 0.00% | 49.11% | 0.6841 | 0.6914 | 0.6883 |
| `ground_plain` | **27.93%** | **5.91%** | 53.90% | 72.43% | 0.6630 | 0.6660 | 0.6700 |
| `ground_grouped` | 21.99% | 2.11% | 45.44% | **74.94%** | 0.6671 | 0.6693 | 0.6711 |
| `ground_future` | 20.24% | 2.81% | 40.80% | 71.07% | **0.3934** | **0.3927** | 0.3945 |

Rank one asks for the exact description among 786 phrasings, using 1,314 recordings. The two text subsets keep the whole gallery. Familiarity is defined against the Bridge training partition even for the starting checkpoint. State scores are mean absolute errors in standardized coordinates, eight samples ahead. Repeating the latest measurement scores 0.6939. No physical distance can summarize a mixture of positions, angles and gripper readings.

The ordinary sampler recovered **367 descriptions**. Only **42 of 711** recordings with new sentences succeeded, versus 325 of 603 with familiar text. Using the primary camera alone gave 24.73% and one still image gave 0.38%. Reversing the recordings still gave 26.48%. These results leave room for recognizing objects and settings without learning much about the direction of motion.

Grouping lost 5.94 percentage points compared with ordinary sampling, with a descriptive session interval of −12.64 to −0.57. Adding future prediction to grouped training changed retrieval by −1.75 points [−5.89, +1.95] and substantially reduced state error. The cue contribution itself is unresolved. The change in error with the correct cue versus no cue was −0.00064 [−0.00585, +0.00540]. Replacing the cue by another sentence changed little overall. A wrong cue was more harmful on the subset where a same-session alternative was available.

On the previous 1,024-image development gallery, predicted speech-to-text matching went from 61.33% to 63.69%, 63.01% and 63.77% respectively. Speech-to-image remained below 1% for all four checkpoints. This is a short transfer study starting partway through the larger run.

**Decision.** Continue with hidden-future prediction. Compare it under ordinary and equal-per-sentence sampling. Retain the ordinary sampling control to distinguish the effect of changing the examples from the effect of predicting the suffix.

[Robot results](scores/grounding/dev.csv) · [Paired comparisons](scores/grounding/dev.json) · [Earlier captions](scores/grounding/spoken_dev.csv) · [Weights and ledgers](https://github.com/tomdif/FiberJepa/releases/download/research-v1/multimodal-grounding.zip) · [Manifest](../artifacts/multimodal-grounding.json)

```bash
python tools/artifacts.py fetch multimodal-concepts multimodal-grounding
python -m experiments.multimodal.bridge_report
```

[See what changed with balanced sampling and synthetic speech](narration.md#development-results)

## Scoring

The [evaluator](../../experiments/multimodal/bridge_eval.py) ranks each description by cosine similarity to the predicted language embedding. All distinct normalized sentences in the partition compete. In the other direction, every demonstration carrying the sentence is a valid match. Give uniform credit within exact ties. Control inputs include just the primary camera, the final primary frame, both cameras, measured state, reversed readings, repeated final readings and one final snapshot of all streams. Keep the original timestamps and missingness for reversal and repetition. Also score the direct encoder similarities.

For every pair of clips from the same recording session with different wording, compare the sum of the two correct affinities with the sum after swapping the sentences. Ties earn half credit. This assignment is harder to solve from the room alone. It is still sensitive to which objects happen to be present.

For completion, retrieve the exact terminal image and state separately from the full partition. Report mean absolute numeric error in training standard deviations over seven coordinates. Compare the real instruction, no instruction, a different instruction and persistence. The incorrect cue comes from the next different instruction in that session in cyclic episode order, or another session if necessary. The same-session subset excludes the fallback. The instruction was assigned to the entire clip and may describe its end. No new action is taken.

The [report](../../experiments/multimodal/bridge_report.py) uses 20,000 paired resamples of recording sessions and retains all queries from each selected session, with fixed galleries. Use sentence resampling for text queries. Effects are first minus second, in percentage points for top-one and raw standardized units for error. Scores on rare classes, the many related interventions and overlap between tasks all warrant caution.

Before training on Bridge, the **intermediate** parent selected one correct description out of 1,314 development clips. It assigned 49.1% of the within-session pairs correctly. Its standardized error was 0.684 with no instruction and 0.691 with the recorded instruction. This was a partial caption fit. These values do not measure the final twelve-source checkpoint.

## Reproduce

Use [the eleven-source data](data.md), [SpokenCOCO](spoken.md), [DROID evaluation annotations](droid-words.md) and the same development parent as in [the caption study](concepts.md). Install the multimodal dependencies first. The source download below is 44.61 GB. Allow about 18 GB more for the clip packs and reusable decoded subsets. Raw observations and instructions remain with the data providers.

```bash
python -m experiments.multimodal.bridge_download --parts meta primary wrist
python -m experiments.multimodal.bridge_download --parts meta primary wrist --check
python -m experiments.multimodal.bridge_data --workers 8
python -m experiments.multimodal.bridge_overlap
python -m pytest -q tests/test_multimodal_bridge.py

for mode in plain grouped future
do
  python -m experiments.multimodal.integrate models/multimodal/partial4096.pt \
    --sha256 783aa4a56b2a7b927675989c582bb090f38aef741f11708408e32638e9fb031f \
    --pairing "$mode" --name "ground_$mode"
done
```

For the development scores, verify the original intermediate weights and traces. Use the [registered training history](../../experiments/multimodal/integration_lock.py) and run the following. The stored prediction files allow offline reconstruction without robot footage.

```bash
python -m experiments.multimodal.integration_lock
python -m experiments.multimodal.bridge_eval models/multimodal/{partial4096,ground_plain,ground_grouped,ground_future}.pt --split dev
python -m experiments.multimodal.spoken_eval models/multimodal/{partial4096,ground_plain,ground_grouped,ground_future}.pt --split dev
python -m experiments.multimodal.bridge_report
```

The reference conversion used PyAV 15.1.0, OpenCV 4.13.0 and PyArrow 21.0.0. Use the published implementation and compare the converted file digests before fitting.
