# Fiber response

A method for PAARBench's pushing settings. Copy this directory intact into `methods/fiber_response` at revision `0695d8e0649575ecc025a802a4ba0c9de0da4824`. The benchmark keeps its visual encoder, action model, goal metric, optimizer, action budget and scoring code.

## Prediction

Each chunk consists of five planar commands. We use the pusher's positions and velocities in the observation stream. Pooling the two axes within one episode, we regress the displacement and next velocity on the physical command and current velocity. We normalize each regressor to unit norm and use a small numerical ridge of 0.001.

\[
p_{t+1}-p_t=a u_t+b v_t,\qquad v_{t+1}=c u_t+d v_t.
\]

The contribution of a command with \(j\) commands remaining after it is \(a+bc\sum_{k=0}^{j-1}d^k\). We limit \(d\) to the interval [−1,1], stack the coefficients from oldest to newest and normalize the resulting row \(h\). If it vanishes we use a normalized constant row. Decompose the chunk \(U\), expressed in training standard deviations from physical rest, into an endpoint coordinate \(e=hU\) and a path \(V=U-h^\top e\). The identity \(hV=0\) pertains to the fitted controller in free motion.

The frozen predictor estimates the next latent from each observed chunk's starting frame and commands. We encode the real end frame and take measured minus predicted visual and proprioceptive features. We fit that vector by kernel ridge regression on

\[
\phi(U) = [1,\ e / \sqrt{2+\|e\|^2},\
                  \mathrm{vec}(V)/\sqrt{8+\|V\|_F^2}].
\]

This map gives the two endpoint and eight remaining path coordinates separate influence. The prediction for a new chunk is the corresponding linear combination of the previous latent errors. No cross-episode statistics enter the regression. At model step \(i\), starting at 1, the adapter adds \(1/i\) of that estimate to the frozen prediction. The base optimizer can differentiate through this function of the proposed commands. It receives no proposed actions from the adapter. Uncorrected predictions supply all regression targets. Before any observation pair is available the original model runs unchanged.

## Evaluation boundary

The correction uses only actions and measured transitions. The adapter ignores the goal, task labels, outcome, simulator state and all other batch elements. We reset the guard, fitted response and all observations at episode boundaries. It stores no checkpoint. The only selected scalar is the regression penalty, declared in `method.yaml`. Use the official selection procedure.

```bash
python scripts/validate_method.py fiber_response
python scripts/evaluate.py fiber_response --setting pushobj --gpus 0
python scripts/evaluate.py fiber_response --setting pushobj_shift --gpus 0
python scripts/evaluate.py fiber_response --setting pusht --gpus 0
```

This is a new adaptation of the Fiber construction to an external latent predictor. The original Fiber PushT controller has its own model, pixel preprocessing and search procedure. Its results belong in a separate comparison.
