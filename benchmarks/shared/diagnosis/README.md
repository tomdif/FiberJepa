# Why did the pushes miss?

**The fingertip often got home alone.** In 98 of the 114 unsuccessful long attempts, the fingertip came within 20 board units of its own target. Just nine ever met the combined position test. All 114 attempts remain failures. We observed the errors during a separate replay of previously recorded actions.

[Trial ledger](initial.csv) · [Counts](initial.json) · [Error after every command](https://github.com/tomdif/FiberJepa/releases/download/research-v1/unified-errors.zip) · [Native replay](../../../experiments/shared/contact_audit.py) · [Analysis](../../../experiments/shared/contact_report.py)

## Two familiar misses

On the [public long panel](../transfer/public.md) the two failed attempts both involved turning the object by over 140°. Each of the other two fits solved the same image pair. The table reports the closest **joint** attempt in each trajectory. Errors are measured at that one instant.

| Public case | Fit | Solved at | Best step | Fingertip | Block | Combined | Angle |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 6 | 0 | 50 | 50 | 1.40 | 12.92 | 13.00 | 2.37° |
| 6 | 42 | 87 | 87 | 11.84 | 9.57 | 15.23 | 2.74° |
| 6 | 3072 | Miss | 84 | 4.01 | 25.27 | 25.59 | 6.37° |
| 18 | 0 | Miss | 25 | 11.10 | 31.21 | 33.13 | 7.92° |
| 18 | 42 | 25 | 25 | 5.89 | 6.24 | 8.58 | 5.05° |
| 18 | 3072 | 89 | 89 | 11.43 | 14.72 | 18.63 | 5.16° |

The board spans 512 units. The simulator requires the square root of the sum of the two squared position errors to be strictly below 20, **and** orientation error to be strictly below 20° on the same step. We choose the earliest step minimizing the larger of these two errors as a fraction of its tolerance. Only steps after an action count.

On case 6 the block came within 20.69 units at its closest. At command 75 it was about that close, while the fingertip was still 128.7 units away. By the time the fingertip came back, the block had moved. On case 18 the block never got closer than 20.64 units. After the best attempt at command 25 the policy kept trying and the fingertip ended over 590 units from target. Incorrect final orientation alone explains neither miss.

## Does the same pattern hold elsewhere?

[New long episodes](../transfer/) supply 3,072 attempts. 84 of the 1,024 starts failed on at least one fit, including 11 that defeated all three. There was some detected contact on 105 of the 114 misses. The table counts unsuccessful attempts in which each condition held **at least once**. Different columns may refer to different times.

| Panel | Misses | Finger close | Block close | Angle close | Block and angle | Combined position |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| New long pushes | 114 | 98 | 61 | 99 | 38 | 9 |
| Public long pushes | 2 | 2 | 0 | 2 | 0 | 0 |
| Public long, stale frame | 137 | 105 | 70 | 102 | 42 | 5 |
| Public short, recorded history | 10 | 7 | 7 | 7 | 7 | 0 |

For the 114 new long misses, 56 failed only the position test at their best joint step, seven failed only rotation and 51 failed both. Only 24 came within 1.25 times both tolerances. In 19 the fingertip ended at least 300 units from target. More retries can make a near solution worse. These measurements motivate testing a path that settles the block early and protects its position during the return. They do not establish that this will help.

## Reproduce

The simulator replay checked **137,823 executed commands** across 4,272 attempts. The archive includes errors and contact indicators. No hidden measurements enter the policy. Check the summaries and verify every step against the hashes of the original action files with

```bash
python -m experiments.shared.contact_report
python tools/artifacts.py fetch unified-errors
python -m experiments.shared.contact_report --raw results/shared/diagnosis
```

With the [original trajectories and data](../transfer/README.md) also installed, use `python -m experiments.shared.contact_audit long` and `python -m experiments.shared.contact_audit short` in the standard environment, then `python -m experiments.shared.contact_audit public` in the H-JEPA environment. All original grades are checked at every executed step. This was a post hoc analysis. Subsequent improvements need separate evidence.
