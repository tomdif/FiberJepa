# Turning on a radio in BEHAVIOR-1K

The R1Pro found the radio and pressed the switch on **10 of 10 public instances**. All ten also succeeded with the linear forecast, and all ten succeeded with the unmodified reference reach. This is evidence for a working task-specific system. The test did not distinguish the three ways of choosing the arm path.

[Protocol fixed before scoring](public-protocol.md) · [File hashes](public-lock.json) · [30 results](public.csv) · [Totals](public.json) · [First reaches](reach-pairs.csv) · [Paired analysis](reach-pairs.json) · [Raw scores and command log](https://github.com/tomdif/FiberJepa/releases/download/research-v1/radio-public.zip) · [Verify or run](environment.md)

## What the robot did

A hand-written [detector](../../experiments/behavior/perception.py) located the radio and estimated its orientation from the head camera's color and depth. The robot used [joint and camera geometry](response.json) fitted on demonstrations to place those measurements in its own coordinate system. It steered toward a reachable stance, chose an arm and used inverse kinematics to construct a path toward the switch.

The [planner](../../experiments/behavior/motion.py) made 32 paths. It projected perturbations of a common reference onto a shared final joint position under the fitted linear response. Actual positions may differ. **Direct** took the reference. **Linear** ranked paths with the linear model and an approach cost. **Fiber** used the learned nonlinear correction in the forecast for that cost. All three used the same navigation and pressing routines. A second approach was allowed within the rollout. Every recorded success occurred during the first reach.

## Results at first termination

| Policy | Success | Mean final Q | Mean steps | Before reach | From reach to success | Mean simulated seconds |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Fiber | 10 / 10 | 1.00 | 563.8 | 267.6 | 296.2 | 18.79 |
| Linear | 10 / 10 | 1.00 | 560.1 | 264.0 | 296.1 | 18.67 |
| Direct | 10 / 10 | 1.00 | 568.4 | 272.4 | 296.0 | 18.95 |

Against either control, Fiber had zero wins, zero losses and ten ties on task success. The small differences in mean steps came almost entirely **before** the controller chose the arm path. Every success came 294 to 298 steps after the first reach started. The evaluator ran at 30 simulated steps per second. An environment can continue receiving proposals while its neighbors finish. We count only through the first termination. The [CSV](public.csv) includes the raw movement and normalized efficiency fields. The [archive](../artifacts/radio-public.json) includes unused proposals too.

| Instance | Fiber steps | Linear steps | Direct steps | First Fiber reach | First Linear reach |
| ---: | ---: | ---: | ---: | --- | --- |
| 301 | 577 | 571 | 571 | Right 27 | Right 27 |
| 302 | 789 | 789 | 789 | Right 28 | Right 28 |
| 303 | 460 | 460 | 460 | Right 28 | Right 3 |
| 304 | 405 | 405 | 405 | Left 27 | Left 27 |
| 305 | 627 | 607 | 607 | Left 27 | Right 28 |
| 306 | 618 | 618 | 618 | Left 27 | Left 27 |
| 307 | 373 | 373 | 379 | Right 11 | Right 11 |
| 308 | 819 | 801 | 825 | Left 25 | Left 25 |
| 309 | 393 | 394 | 393 | Right 27 | Right 27 |
| 310 | 577 | 583 | 637 | Left 27 | Left 27 |

### Did the different rules actually choose different paths?

Yes. A [post-run calculation](../../experiments/behavior/reach_pairs.py) identifies the first proposed trajectory from the commands. At action 45 of the reach, every reference passes the same ready posture for that arm. The 31 seeded alternatives add known perturbations, each scaled toward zero separately for each joint to respect its limits. For each candidate we test whether every joint command is compatible with this range, allowing 0.0000002 radians for float32 rounding. The correction for the projected final position at this early waypoint is bounded below one trillionth of a radian.

- Fiber and Linear each had exactly one compatible index on every first reach. They used the same arm and perturbation on eight instances. Fiber never selected the reference.
- Direct uses index 0 by construction. Its commands are compatible with index 0. A zero perturbation alone cannot exclude another candidate scaled all the way to zero.
- The index describes a perturbation of a path built for that robot's current target. The same index can produce different actual motions. No paired start had identical hashes of the full RGB, depth and robot state buffers. The hashes also differed at the first reach. A difference in one byte is enough to change a hash. This comparison cannot isolate the effect of the ranking rule.

## Scope

This unofficial pilot covers one task from the [2026 challenge](https://github.com/StanfordVL/BEHAVIOR-1K/blob/cd28eb2f978d3120c9ef8fd6ec0d4e3b25741def/docs/challenge/evaluation.md). We ran one rollout per controller on each of the first ten `public_test` indices, grouped by five with the stock limit of 3,224 steps. All six groups ran to completion without a restart, timeout or replaced score. The [70 training attempts](training.md) include failures and timeouts and are excluded from these counts.

We used Stanford's [Isaac Sim 6.2 migration](environment.md) after Isaac Sim 5.1 failed on this host. We made no challenge submission. The public scene pool is small, the simulator can vary between restarts, and the radio detector and approach were built for this particular task. The [better 16- and 32-step forecasts](README.md#can-we-predict-the-hands-position) did not translate into a measurable success gain here. We have no evidence from this experiment of broad household competence or reliability on physical robots.
