# Correcting what the model sends

A fingertip that repeatedly moves sideways when asked to go forward provides a clue about the controls. Estimate the discrepancy from successive images and use it to change the next request. The best [practice rule](design.md) was `outgoing`. It corrects what the planner sends while leaving its previous command history alone. None of the eight variants saw the control transformation or real actuator inputs.

[Design before practice](https://github.com/tomdif/FiberJepa/tree/541be17/benchmarks/shared/response) · [Online estimate](../../../fiber/response.py) · [18,432 first hits](practice.csv) · [All eight settings](practice.json) · [Executed requests and replay receipts](https://github.com/tomdif/FiberJepa/releases/download/research-v1/unified-response.zip) · [Independent protocol](protocol.md)

## Practice results

Each row covers all 256 practice goals and three fixed Unified fits, with a new image every five commands. Misses cost 90 moves. The previous unmodified planner and the selected correction use identical paths for the first decision, before there is anything to learn within the attempt.

| Control response | Correction | By 25 | By 50 | By 90 | Mean moves |
| --- | --- | ---: | ---: | ---: | ---: |
| Unchanged | Off | 527 | 628 | 710 | 39.37 |
| Unchanged | On | 527 | 629 | 709 | 39.32 |
| Uneven axis strengths | Off | 189 | 331 | 489 | 62.77 |
| Uneven axis strengths | On | 423 | 537 | 646 | 47.15 |
| Rotated 12° | Off | 94 | 203 | 347 | 73.44 |
| Rotated 12° | On | 420 | 556 | 678 | 46.47 |

The correction recovered 203 failures and lost 46 earlier successes under uneven gains. Under rotation it recovered 338 and lost seven. It lost one ordinary success. Changing only the diagonal coefficients helped with scale but reached just 353 on rotation. The full two-dimensional estimate can correct errors that couple the axes. The `outgoing` variant led `steady` by only four points in the weighted decision. Practice selection gives no independent estimate of generalization.

## Cross-platform arithmetic

The first local verification failed for rotated inputs. Both computers used NumPy 2.2.6. One CPU's matrix product rounded both products separately while the simulation CPU fused the second multiply and addition. On [a deterministic check](../../../tests/test_control_arithmetic.py) over four sign assignments, 160 of 720 rotated components differed by at most 1.11 × 10⁻¹⁶. This matters for a byte-for-byte action digest.

Before evaluating the fresh draw we [specified the simulation CPU's operation order](../../../experiments/shared/actuation.py), including exact binary64 constants for 12° and one rounding for the last multiply and addition. The original records and hashes are unchanged. The local and simulation hosts both rebuilt all 18,432 effective-input hashes covering 879,338 executed requests. The simulation host replayed every trajectory again with the explicit arithmetic and reproduced all first hits. The [control study](protocol.md) uses these explicit operations in both execution and verification.

```bash
python -m experiments.shared.response_report
python tools/artifacts.py fetch unified-response
python -m experiments.shared.response_report --raw results/shared/response-practice
```

Replaying physics also needs the original simulator, the practice images and the three Unified fits. Run `python -m experiments.shared.response --verify` to check all earlier outcomes.
