# How precisely should the arm stop?

The original [camera-controlled switch experiment](press.md#where-did-the-additional-commands-go) tied a simple gain on all 400 outcomes. The learned motor used more steps and saturated the observed contact channel more often. Here we change the final movement, keep the cameras and effect model fixed and test the change on fresh starts and novel board arrangements.

## Predicting the last movement

The [optical training set](sensors.md#training-and-development) has 927 wrist heights at button changes on rig A. Their 25th, 50th and 75th percentiles were 116.17, 118.34 and 120.51 mm. Use the upper quartile as the initial destination. Limit the remaining requested downward travel to this height. Begin withdrawing when the hand is within 1.5 mm vertically after at least two press commands, or after ten press commands. The initial approach, lateral alignment and observation logic stay fixed. If the light change is missing and the planner immediately repeats the same button, use the median and then lower quartile.

| Condition | Estimate of motion | Requested maximum descent step | Endpoint |
| --- | --- | ---: | --- |
| Carry | Learned | 13.800 mm | Original overshoot |
| Linear | Proportional | 13.800 mm | Original overshoot |
| Gentle | Learned | 13.800 mm | Observed event height |
| Gentle gain | Proportional | 13.800 mm | Observed event height |
| Brisk | Learned | 17.296 mm | Observed event height |
| Brisk gain | Proportional | 17.296 mm | Observed event height |

The cap governs the requested change. The actual hand can travel a different distance. The motor always uses the same 5,244,250-parameter file with three local refinements. No network receives a force from the evaluation instrument.

## Pilot

On 20 development resets all four new settings solved all 20 boards in 264 presses each. None of the gripper observations at the switch events saturated. The original learned method used 4,492 commands, Gentle 4,268, Gentle gain 3,973, Brisk 4,028 and Brisk gain 3,793. A separate pilot exercised a new physics measurement and both kinds of boards. On one six-press development case the peak simulated button load changed from 325.9 N to 3.0 N with Brisk and 21.2 N with Brisk gain. These examples motivated the following comparison. No development seed enters it.

## Locked test

Use 400 further simulator resets of the original five tasks and 400 **custom recombinations** using the same arm seeds. To generate each custom case sample a new 24-bit start, choose a subset of 6, 8, 12, 16 or 24 switches without replacement and apply the evaluator's true change matrix to set the required goal. This keeps the minimum length distribution fixed across studies. Use OGBench's task-info interface with no change to the dynamics, 1,000-command cap or simultaneous success check. Verify the actual observations after reset. Keep solutions, event times, task number, button measurements and numerical goals out of the policy. The supported arm observations still include the clipped gripper channel.

**Primary comparison** is Brisk versus Carry on the 400 recombined boards. Report success, mean episode peak normal load and commands (timeouts charged in full). Report the other four conditions, the same contrasts on the five standard boards, individual tasks, worst episodes, paired 95% intervals from 20,000 resamples within minimum length, press count, misses and normal impulse. These are multiple endpoints with no pooled test. Compare with the matching gains to isolate the learned model's contribution.

### Independent contact measurement

During replay split each 50 ms simulator call into its 25 original 2 ms steps. At every step, sum the normal components reported by MuJoCo for contacts between a robot geometry and a moving button body. Count neither button housings nor finger-on-finger contact. The largest sum in one episode is its peak. Multiplying the total sum over steps by 0.002 s gives the simulated normal impulse. This is a sum of magnitudes. It need not equal the net force on the hand. Contact parameters and solver settings matter. The numbers do not predict safe hardware loads.

Verify state and image equality between the ordinary execution and this instrumented replay, including the arm readings and button changes. Rebuild each decision separately from its stored arm readings and optical votes. The custom patterns are generated independently from training. Coincidental bit overlap is possible. They use the original wiring, wrist frame and camera setup.

[Registration](contact_switch.json) · [Endpoint rule](../../experiments/packing/press_limit.py) · [New boards and runner](../../experiments/packing/contact_switch.py) · [Measurement](../../experiments/packing/press_force.py)

## Results

**All six controllers solved all 800 boards each.** Brisk reduced both peak load and command count relative to Carry on **every** recombined board. Changing where the descent stops explains most of the reduction. The same rule helped the proportional controller. At a fixed requested rate and endpoint, the neural motor usually produced smaller loads and took more commands than the proportional controller.

### Recombined boards

Each row has 400 matched starts. Peak columns describe one maximum per episode, including all contact on approach and withdrawal. Impulse is the mean over entire episodes. All forces are in the simulator.

| Method | Total commands | Mean peak N | Median N | P95 N | Worst N | Impulse N·s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Carry | 86,898 | 382.40 | 393.87 | 418.85 | 453.32 | 43.224 |
| Linear | 81,521 | 431.59 | 442.84 | 458.76 | 461.10 | 77.551 |
| Gentle | 82,126 | **2.14** | 2.07 | 2.29 | 17.12 | 0.557 |
| Gentle gain | 77,516 | 12.06 | 12.34 | 12.99 | **14.43** | 1.052 |
| Brisk | 77,423 | 3.11 | 3.03 | 3.33 | 16.45 | **0.521** |
| Brisk gain | **74,008** | 25.21 | 22.68 | 36.31 | 47.39 | 1.325 |

Brisk minus Carry was **0.00 percentage points** for success, **−379.28 N** [−382.37, −376.18] for mean peak and **−23.69 commands** [−24.18, −23.22] per attempt. The paired bootstrap on success is degenerate at zero because every method solved every trial. It cannot rule out rare failures. Brisk gain minus Linear was −406.38 N and −18.78 commands.

Brisk minus Brisk gain was **−22.10 N** [−22.70, −21.49] and **+8.54 commands** [7.78, 9.28]. Brisk had the smaller peak in 399 trials and larger peak in one. It accumulated less impulse on all 400. Gentle minus Gentle gain was −9.93 N [−10.02, −9.81] and +11.53 commands [10.86, 12.19]. The lower mean peak did not guarantee a smaller worst load.

Each method used 5,328 button changes. The theoretical minimum summed over boards is 5,280. The initial visual plan was incorrect in 19 episodes. After updating the estimates, 396/400 used a minimum-length solution.

### Standard boards

| Method | Total commands | Mean peak N | Median N | P95 N | Worst N | Impulse N·s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Carry | 89,361 | 371.07 | 385.62 | 418.54 | 463.78 | 41.863 |
| Linear | 84,493 | 434.39 | 443.87 | 458.68 | 465.27 | 84.633 |
| Gentle | 85,090 | **2.16** | 2.08 | 2.27 | **6.57** | 0.554 |
| Gentle gain | 79,217 | 12.05 | 12.33 | 12.65 | 13.94 | 1.044 |
| Brisk | 80,405 | 3.50 | 3.07 | 3.29 | 44.87 | **0.519** |
| Brisk gain | **76,001** | 26.74 | 25.92 | 32.41 | 42.79 | 1.356 |

Brisk minus Carry was −367.57 N [−369.53, −365.61] and −22.39 commands [−22.94, −21.85]. Against Brisk gain it was −23.24 N [−23.77, −22.66] and +11.01 commands [10.20, 11.79]. Each method used 5,306 changes, including 394/400 minimum-length solutions. All six made 17 initial plan errors. Neither experiment produced a press attempt with zero changes, repeated changes or a physical button different from the selected button. A mechanically accurate press can still be a planning error.

### Large individual loads

We inspected Brisk and Gentle episodes exceeding 10 N **after** looking at the results. Four Brisk runs on standard task 3 reached 44.84–44.87 N. All four chose optical action 18. The peak occurred 12 ms into the same phase of descent, one command before the light changed. Wrist height started that command near 146.88 mm. The maximum during the command containing the change was much smaller. Measuring only when the light changes would overlook these peaks.

Two other episodes crossed the threshold, both on recombined boards. Brisk recorded 16.45 N on action 7 and Gentle 17.12 N on action 0, each on the first physics step of withdrawal. These records locate the transients. They do not establish the cause. Sensor clipping, contact geometry and simulator integration matter. No hardware was tested.

The independent replay verified 974,059 commands and 24,351,475 physics samples. Rebuilding all decisions from their recorded observations also matched. We regenerated the report from the release archives. The two board sets share 400 arm resets, so we analyze each set separately.

[All 4,800 trials](contact_switch_results.csv) · [Per-task results and paired intervals](contact_switch_results.json) · [Six peaks](contact_tail.json) · [Analysis](../../experiments/packing/contact_report.py) · [Tail analysis](../../experiments/packing/contact_tail.py) · [Standard archive](../artifacts/packing-contact-official.json) · [Recombined archive](../artifacts/packing-contact-random.json) · [Reproduce](../../docs/packing.md#simulated-button-loads)
