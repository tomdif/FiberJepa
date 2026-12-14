# Learning from independent descriptions of one scene

A person can name the objects in a picture without using the same words as somebody else. If the model attends mostly to the exact speech sounds and spelling of a sentence, it may match speech to text without learning what is visible. Can the words that different observers use for the same picture help?

This is an exploratory training comparison on [SpokenCOCO development data](spoken.md). At step 4,096 of the [projected continuation](continuation.md), matching speech to a transcript succeeded on 61.33% of queries. Finding the right photograph from a recording succeeded on only 0.51%, against 0.098% for uniform choice. The two galleries and success definitions differ. The gap motivated this follow-up. The full registered continuations keep their original training settings.

## Paired experiment

Start three fits from the same intermediate model, reset AdamW and use the [same additional 3,120 updates](../../experiments/multimodal/consolidate.py). Give each fit identical minibatches of 256 distinct pictures with their audio and text, including identical random crops and masking. Also revisit the same 128 examples from an earlier source at each step, using the same projection rule, clipping, mixed precision and peak learning rate of 0.0002. No additional goal batches enter these three fits.

| Run | Additional targets |
| --- | --- |
| `concept_plain` | None |
| `concept_one` | Words of the sampled sentence |
| `concept_group` | Words in the different captions of the same training photo |

Select the 4,096 most widespread training words after removing words found with fewer than ten or more than 20% of the training pictures. Use contiguous lower-case letters or digits. A word has one vote in each distinct normalized sentence, irrespective of repeated mentions and extra readings. For the group run, add votes across captions. Multiply votes by the square root of one plus the log inverse image frequency with add-one smoothing. Normalize to a distribution. The dictionary uses all training captions in both word conditions. A target with no selected words has zero weight.

A single shared projection predicts this distribution from five embeddings. Use the photo itself, predictions of the photo from sound and text separately, and predictions of sound and text from the photo. The [extra loss](../../experiments/multimodal/consensus.py) is 0.8 times the average cross entropy across these predictions. Scale cosine similarities by 1 / 0.045. Clip the projection gradient separately. The projection adds 524,288 parameters during training and is absent from every exported model. In all three runs the original retrieval and joint prediction terms remain unchanged. No new recording, teacher network, external text embedding or picture label enters the experiment.

## Decision rule for a follow-up

Use the final step of each fit. Compare speech-to-picture top-one recall in the complete 1,024-picture development gallery. Also report all other directions, direct matches, 5- and 10-way cutoffs, interventions and performance on new text. Resample pictures with all their descriptions. Treat the results as development evidence. An improvement in recovering the extra words during training does not establish better picture retrieval.

If either extra loss fails to help speech-to-image recall, keep the ordinary loss ahead of that variant. Prefer the simpler loss for an unclear gain, especially if sentence retrieval declines. Further changes based on these results require their own evaluation. The 5,000-photo and external galleries are excluded from this development comparison.

## Reproduction

Use the same [processed training and development data](spoken.md), earlier [training packs](data.md) and the intermediate model `partial4096.pt`. Its provenance includes the original optimizer schedule and the exact number of completed steps. This is a development checkpoint.

```bash
for mode in plain one group
do
  python -m experiments.multimodal.consolidate models/multimodal/partial4096.pt \
    --sha256 783aa4a56b2a7b927675989c582bb090f38aef741f11708408e32638e9fb031f \
    --name "concept_$mode" --mode "$mode"
done
python -m experiments.multimodal.spoken_eval \
  models/multimodal/{partial4096,concept_plain,concept_one,concept_group}.pt --split dev
python -m experiments.multimodal.consolidation_lock --write
python -m experiments.multimodal.consensus_report --write
```

Use a separate empty output tree when training. The lock command refuses to overwrite an existing record. For an offline release check, omit `--write` from the last two commands.
