# Does training on varied bodies teach a shared predictor how contact works?

## Fixed training comparison

Start all three continuations of each fit from the same [Unified v2 file](../unified-v2/fits.json). Use the [new orientation convention](../../../fiber/harmonic.py) throughout. Keep the encoder, inverse dynamics, action proposals, route memory, calibration, search budget, uncertainty calculation, score and feedback procedure fixed. Continue updating only the 102,500 parameters of the local interaction predictor. The full checkpoint retains 3,588,993 learned parameters and 1,464 calibration values. Including 16,384 new updates, training totals 96,480 updates per fit, of which 18,000 trained path proposals. Report simulations and research runs separately.

| Name | The last 96 examples in a batch | Two of the nine context values |
| --- | --- | --- |
| `repeat` | Reuse the original collection of 33,218 training paths | Magnitudes of the pusher's second and third image moments |
| `varied` | New collection of 65,536 [varied pushes](experience.md) | Same as repeat |
| `signed` | Exactly the same varied pushes as above | Two components of the object's second image moment expressed relative to its measured orientation |

The change from repeat to varied tests the additional experience as a package. The sample pool, distribution of actions, resets and bodies all change. The change from varied to signed tests swapping the two features. The magnitude of a complex moment is invariant to reflection. Its components in a consistent object frame can distinguish a left-facing and right-facing corner. Position, scale and angle still come only from the images. The [implementation](../../../fiber/morphology.py) applies the same computation to every image in every task.

Use three training seeds (0, 42 and 3072) and 256 trajectories per update. Use common random numbers within each seed. Retain 32 draws from each of the four original training archives and an additional 32 from the longer [training pushes](../rollout/README.md). Vary the final 96 as specified above. Reuse the earlier image confidence, visibility masks, one-step and five-command restarted forecast losses, latent prediction and variance terms. Use AdamW with a one-cycle peak rate of 0.00018, a ten-percent rise, weight decay 0.003, gradient clipping at one and a running average of the weights with minimum update fraction 0.0125. Keep the last average and all three seeds. No early stopping and no best-run selection.

[Training](../../../experiments/shared/silhouette_fit.py) · [Objective](../../../experiments/shared/silhouette_loss.py) · [Image measurements](../../../experiments/shared/silhouette_cache.py)

## What counts as evidence

The 96 pilot pushes motivated the correction and are development data. We can run all fits on their known sequences to measure forecast errors. The results do not establish new task success. Keep the original v2 tests, criteria and artifacts intact. The evaluation of these continuations must use fresh tasks with the training distribution and procedure already fixed, the same weights and controller across all tasks, and a separately published protocol. The network never receives a simulator shape label, contact event, true orientation, desired action or evaluation score as an observation. The same reference command sequence is supplied to each model only in the fixed-path diagnostic.
