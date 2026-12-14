# Does extra capacity help when a new modality pairing arrives?

The first [size study](scale.md) compares models after learning from eleven sources. Now continue each size on photographs and natural spoken and written descriptions. The paired inputs use the same records across sizes. The question is whether extra capacity improves semantic predictions while preserving earlier skills. The experiment follows earlier development results from smaller models. It does not select a size for each task.

**Primary measure** is predicted speech-to-image recall at one on the full SpokenCOCO validation gallery, Large minus Small. Match each of 25,035 recordings to one of 5,000 photographs. Keep all recordings of a photograph together in the paired bootstrap. Report the complete 21-direction caption panel, the previous skills and the corresponding change from each size's own first-stage checkpoint. Also test all three new fits on [Flickr8k](flickr.md) without retraining. Secondary comparisons are descriptive. The original twelve-source comparison and its primary fit, `shared12_s0`, remain unchanged.

| Continuation | Initial model | Parameters | Embedding width | Prespecified seed |
| --- | --- | ---: | ---: | ---: |
| `voice_micro42` | `unified_micro42` | 1,035,048 | 96 | 42 |
| `shared12_s42` | `unified_s42` | 4,436,016 | 128 | 42 |
| `voice_base42` | `unified_base42` | 17,086,608 | 192 | 42 |
| `voice_large42` | `unified_large42` | 56,327,584 | 256 | 42 |

Reuse the exact Small repeat already in [the continuation plan](continuation.md). Follow the same steps for all three other fits. Use the original [projected update](../../experiments/multimodal/continual.py), 26,624 updates, 128 rehearsal examples and 256 photographs per step, BF16, FP32 parameters, gradient cap 1 and a common peak rate 0.00025 in this stage. Reset the optimizer at this transition. No new inference heads are introduced. Keep the last weights for every model. Check the full schedule, nonfinite values, conflicting gradients, sampled changes in parameters and earlier-task retention.

Use the declared input partitions, eligible episodes, speech labels, augmentation and candidate galleries of the two prior protocols. Timing and GPU model can differ by fit. The first stage had size-dependent learning rates. One training seed and a common data budget test these four specific recipes and do not establish a scaling law.

```bash
for size in micro base large
do
  python -m experiments.multimodal.continual "models/multimodal/unified_${size}42.pt" \\
    --name "voice_${size}42" --seed 42 --mode projected
done
```
