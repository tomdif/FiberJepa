# When do two PushT episodes start the same way?

**The archive has 18,685 episodes but only 185 distinct initial state vectors.** Each occurs in a run of 101 episodes. This matters when performance on new episodes is used to argue for transfer. An evaluation window can begin partway through an episode. Two episodes with identical initial conditions can have different paths, start images and goals.

[Exact counts and state digests](families.json) · [Source audit](../../experiments/shared/families.py) · [Data setup](../../docs/standard.md#environment-and-data) · [Shared training boundary](design.md)

We compared all seven stored PushT state coordinates at episode offset zero by exact numerical equality. Each distinct vector defines a reset family. The policy never sees these values or family IDs. The equality check does not measure visual similarity or rule out near duplicates. It cannot establish that a model has memorized a trajectory. The audit took place after development trials and before grading the new reserved panels.

## One policy trained across four tasks

The 2,983 PushT training episodes in the restricted pooled experiment cover **45** families. None of the following draws uses an episode in the training set. The last column counts *draws*, including repeats.

| PushT panel | Draws | Source episodes | Reset families | Draws sharing a reset with training |
| --- | ---: | ---: | ---: | ---: |
| Initial development | 64 | 64 | 37 | 64 |
| Reserved within the original prefix | 64 | 64 | 33 | 64 |
| Three public draws | 300 | 299 | 144 | 60 |
| Public native draw | 50 | 50 | 45 | 11 |
| Further development | 256 | 256 | 118 | 1 |
| Further reserved | 2,048 | 2,048 | 141 | 12 |

The [additional selection](../../experiments/shared/offprefix.py) samples after the 550,000-row fitting prefix. Of 4,825 eligible episodes we take 256 for development and preserve the next 2,048 for confirmation. We keep all 2,048, including the 12 with a shared training reset. **320 draws from 23 families** also avoid every reset in both development panels and pooled training. This definition applies to the pooled study. Previous public or specialist runs could have seen those families. Treat related draws as a group for uncertainty estimates.

For the other three tasks we compared the first stored observation of each source episode, using position and velocity vectors on Cube and Reacher and proprioception on TwoRoom. In 10,000 episodes per task we found 10,000 unique vectors on Cube and Reacher and 9,999 on TwoRoom. No development, reserved, public or native draw shared an exact recorded initial vector with the respective pooled training set. This check can miss shared layouts and objects.

## What changes for earlier results?

The [standard specialist](../standard/README.md) used a longer training prefix. Its 9,733 eligible training episodes span **all 185 reset families**. All 300 public PushT draws and all 1,607 prospective episodes therefore have a training counterpart at reset. The original episode exclusion is valid. The scores describe new episodes drawn from familiar initial conditions. Intervals that resample individual episodes do not capture uncertainty across new families.

For [CLEAR](../clear/README.md), the longer restricted training pool of 9,117 episodes also covers all 185 families. The shorter 3,047-episode pool covers 45. Of the 300 Strict and 300 Moderate draws, respectively, 300 and 300 share an initial state with the longer pool, and 60 and 60 with the shorter one. No draw reuses a training episode in either pool.

## Check the finding

With the four source archives installed, fetch the pinned lists and compare the audit to the saved result.

```bash
python tools/artifacts.py fetch clear-models
python -m experiments.shared.families
```

`python -m experiments.shared.families --offline` checks the report structure and invariants. It skips reading source state vectors. No scores or model outputs enter either check.
