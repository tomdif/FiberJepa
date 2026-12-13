# Monitoring disclosure for the corner handoff experiment

At about 10:12 UTC on December 13, 2026, a status check displayed a summary of the completed `clear` arm at fit 0 from the [runner](../../../../experiments/tempo/corner_trial.py). This included outcome counts. The [protocol](protocol.md) called for viewing only progress counts before completion. This was an accidental interim view of one reference arm. Neither arm of the primary `once` versus `mix` contrast was displayed.

The [registration](lock.json) had been published before the run began. No code, study design, analysis, model, sample, stopping rule or trial was changed in response. The original run continued. The status check now uses file counts and process exit status without reading the run log. A separate check during the run verified all registered input hashes, including the weights, against the existing registration.

The result should be read with this deviation in mind. The study cannot be described as fully blinded during collection. This note is separate from the frozen protocol and predates completion.
