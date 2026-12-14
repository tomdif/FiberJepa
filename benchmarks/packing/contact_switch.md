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
