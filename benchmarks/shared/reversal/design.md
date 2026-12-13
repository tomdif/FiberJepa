# Can the controller recover from a change once a push is underway?

The [first independent comparison](../response/README.md) found a large advantage for correcting fixed control errors. After a reversal, the slow camera left an unresolved difference at 90 commands. Among trials still open at command 40 for both policies, correction had fewer subsequent successes. The two policies could already have changed the state differently. A controlled comparison needs a shared history.

## New source

Generate four groups of 256 cases using [the 75-command sweep generator](../../../experiments/shared/turn_return.py), seed 37939212, in original group order. Take the first qualifying draws. Check that native endpoint images differ from the other generated cases, including the new outline study. Keep all 1,024 cases regardless of any later result. Publish the full action witnesses under nominal commands and report inverse feasibility under all four [existing actuator maps](../../../experiments/shared/actuation.py). The simulations check where rounded inverse commands land. No model sees those commands or the mapping.

## Experiments

Use the same fitted joint controller at both camera rates and across the five skills in the [outline study](../outlines/design.md). Vary only response estimation for the mechanism tests. Use the three preselected fits. A camera image arrives after five or ten requests. Use 90 commands, the first native hit, verified effective-command replays, and the same 641 forecasts per decision.

1. Compare ordinary correction with the estimator selected by the [existing practice rule](../adaptation/design.md) on normal, uneven, rotated and reversing controls. In the last condition the original hidden gain and rotation reverse after 40 commands. This comparison measures performance of the complete policies from reset. Also report the uncorrected model and the previous Combined controller as references.
2. On reversing controls, run both estimators from a **common physical trajectory**. Use ordinary correction for both runs through the first request block after command 40. Each receives its first observation affected by the reversal at command 45 or 50. For the intervention only, switch at that observation to the selected estimator with all accumulated sufficient statistics retained. Assert equality of requested controls through the entire shared prefix including on early successes. Compare later completions among attempts with an identical unfinished history. This fixed experimental switch is an instrument for measuring recovery. The full deployed policy never receives a switch time.

If ordinary correction wins practice, keep it as the deployed setting and use `both` as the named intervention at both rates. Do not change any weights, estimator choice or retry schedule after seeing any independent scores. Publish the exact variants, directions, thresholds and paired analysis with the registration before starting evaluation. This tests changes in simulated control laws. Physical failure modes remain unmeasured.
