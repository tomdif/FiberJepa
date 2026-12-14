# When speech and writing compete

After the [first test](modifiers.md#reserved-results) we saw a drop in spoken timing accuracy when adding writing. Replacing text with repeated voices, or keeping both voices and adding text, left some [evidence of interference](modifiers.md#what-explains-the-speech-loss). Can a change of coordinates improve how these inputs share the readout?

This follow-up leaves the trained JEPA, 1,680 training phrases, sampled voices, optimizer, objective, number of requests, dropout, 145,030 trainable readout parameters and inference interface fixed. Each input is represented by local features and a 320-dimensional summary consisting of the memory average and embedding. Change only the preprocessing of the summary.

| Training input | Summary transform |
| --- | --- |
| Original, both | A common mean and standard deviation from the written inputs and all four voices |
| Separate | A separate training mean and population standard deviation for written and spoken inputs |
| Rotation | Separate statistics, then turn the text summary toward the mean speech summary with an orthogonal map |
| Shuffled rotation | The same lookup with randomly reassigned phrase pairs |
| Audio only | Two voices for every request, retaining the earlier fit |
| Text only | The same text twice with independent dropout, retaining the earlier fit |

For a matrix X of standardized written requests and a matrix Y of the same requests averaged over four standardized voices, factor XᵀY = UΣVᵀ. Use Q = UVᵀ to align row features XQ. Shuffle Y for the last mapping with a single permutation drawn at seed 72164. Allow reflections. The statistics require 640 extra stored scalars beyond the common version. Storing a rotation adds 102,400 fixed coefficients. They use training pairs. This is an intervention on a shared encoder. The [alignment theorem](https://arxiv.org/abs/2610.39302) concerns independently trained encoders under assumptions that this experiment does not satisfy.

## Test specified before the follow-up fits

Use the previous seeds 431, 744 and 1193. The primary change is separate minus common normalization in exact speech accuracy on a new set of 84 directives. Report the same difference for writing. Score the two rotation controls separately. Also compare against the single-input fits on their respective sensors. Call a change a remedy only if speech improves with a lower paired interval above zero and the change on writing has a lower bound above −2 percentage points. All comparisons reuse the same underlying test requests. The 95% percentile intervals resample requests within class, with all seeds and voices kept together, for 20,000 draws. They describe these examples and fits.

The extra phrasing and voices are a new internal stress test. The model developer knows the vocabulary and the earlier mistakes. No evaluation prompt may appear in the training lists or earlier evaluation lists after punctuation and case normalization. Use the fixed readouts on the original voices and words as well. These earlier scores remain exploratory. The paired controller is unchanged, so no additional simulated trials are required.
