# Can the same predictor connect real instructions to motion?

A successful forecast on an arm trajectory can coexist with very weak [instruction retrieval](droid-words.md). Can one set of weights identify a task from the motion of a real robot and use the instruction to predict how it ends? Introduce a thirteenth training source, Berkeley [BridgeData V2](https://rail-berkeley.github.io/bridgedata/), while retaining the earlier sensor, image, speech and language workloads.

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

The reference conversion used PyAV 15.1.0, OpenCV 4.13.0 and PyArrow 21.0.0. Use the published implementation and compare the converted file digests before fitting.
