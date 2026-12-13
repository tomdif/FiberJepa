# Corrections and reproducibility

This page points to the original records, including cases where a correction changed a reported number. The linked protocols and commands give the scope of each check. A successful action replay verifies an outcome in the specified simulator. It does not establish independence from development data, comparable training cost or performance on a robot.

## Interpreting the controller comparisons

* **Camera timing.** We initially described ten moves between images as matching the reference solvers throughout the trial. [All 1,050 reference logs](../benchmarks/shared/interval/README.md#public-h-jepa-starts-with-ten-commands-per-observation) show an additional decision before the last five moves. [Results on the same decision schedule](../benchmarks/shared/turn_return/public.md) keep the strict schedule in separate rows.
* **Reset state in FourRoom.** A simulator shared memory with the source position. The initial distractor could move between trials. [All 300 affected attempts](../benchmarks/shared/horizon.md#fourroom-correction) were replaced with fresh copies and byte-checked first images. Six first hits changed. Both versions are available.
* **Repeated arrangements.** Different trajectories can share an initial state. The [reset audit](../benchmarks/shared/families.md) identifies repeated PushT families. The [transfer report](../benchmarks/shared/transfer/README.md) distinguishes exposure to shorter practice episodes. The [Cube audit](../benchmarks/shared/confirmation/cube-history.json) records earlier episode use. A public list of starts remains familiar even when a new policy runs on it.
* **Changed input response.** A matrix product rounded slightly differently across two CPUs. [Explicit operations](../benchmarks/shared/response/practice.md#cross-platform-arithmetic) reproduced the action hashes of all 18,432 practice trials and every replayed first hit. The new study fixed the arithmetic before evaluation.
* **Parallel reference jobs.** Two workers briefly covered the same four PushT episodes for LeWM seed 44. [An isolated repeat](../benchmarks/hjepa/replay.md) reproduced the retained results.
* **Single-cube pickup.** [One first hit](../benchmarks/hjepa/stride/README.md) on case 20, fit 0 moved from command 27 to 28. The final grade was unchanged. The development checks also record small numerical differences in commands.

## Earlier shape and camera experiments

* **Local filenames.** While developing a new variant we temporarily replaced an existing `pivot.py` locally and on the evaluation host. A separate local name collision affected `relay.py`. Both registered sources were restored before committing. The [incident report and rerun](../benchmarks/tempo/recheck.md) cover the evaluation window for `pivot.py`. All 3,440 attempts reproduced exactly.
* **Geometry summary.** A diagnostic assumed 60 outline and camera pairs where the newer study used 240. The [corrected analysis](../benchmarks/tempo/results.md) regraded the traces. All primary outcomes were unchanged.
* **Handoff study.** A progress check displayed the results of one reference arm before completion. [The disclosure](../benchmarks/tempo/corners/handover/monitoring.md) records the exposure and which arms it concerned. The protocol and collection continued unchanged. This study was not fully blinded.
* **Local output collision.** The handoff report originally wrote a local output to the input filename. The original table was restored from the registration, checked against the evaluation copy and analyzed again. Use [the dedicated audit command](../benchmarks/tempo/corners/handover/README.md#reproducibility-and-deviations). It verifies the source hashes and keeps outputs separate from inputs.

## Verifying a result

Start at the [benchmark index](../benchmarks/README.md). Each study links to the cases, grading rules, sample sizes and any special environment requirements. The [artifact catalog](../benchmarks/artifacts/README.md) lists downloadable archives with hashes. Follow the analysis command on the study page to rebuild a table. Where available, the physics replay command also checks the underlying actions in a fresh simulator.
