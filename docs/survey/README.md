# What should Fiber learn from other JEPAs?

**Give the same robot three possible pushes. Ask it which one leaves the easiest recovery if it slips.** That is the experiment we would prioritize. It links Fiber’s original idea, several ways to reach one endpoint, to a prediction a robot could use. A model can be excellent at forecasting motion and still choose the wrong push.

[Search the index](#search-the-index) · [Seven experiments suggested by the code](alternatives.md) · [Papers](papers.jsonl) · [Code references](projects.jsonl) · [How we searched](coverage.md) · [Release terms](../related-work.md) · [Fiber design](../differences.md)

## Four decisions for the design

| Question | Evidence | What it changes |
| --- | --- | --- |
| Is the world model useful as a judge? | [CriticJEPA](https://arxiv.org/abs/2611.32357v1) found informative rankings for goal-directed proposals even when prolonged gradient search gave poor rankings. [D-JEPA](https://arxiv.org/abs/2609.24749v1) trains decisions on executed alternatives. | Save exactly which paths were available. Run every selector on the same paths. Count separately how often **any** path could work and how often the selected one did. |
| What should a forecast describe? | [Traj-LeWM](https://arxiv.org/abs/2608.14125v1) considers the path along with its endpoint. [Progress-JEPA](https://arxiv.org/abs/2607.25337v4) relates predictions to the time available. [HandoffSelect](https://arxiv.org/abs/2612.05107v1) looks at the state left for the next skill. | Predict which follow-up moves will still work with the time left. Compare against a scalar success head and a head that predicts the same three scores without a wider embedding. |
| When should the previous push change the next one? | [LeMémoire](https://arxiv.org/abs/2611.38780v1) conditions planning on collected transitions. [Cho and Chunara](https://arxiv.org/abs/2612.08301v1) use action-dependent corrections within one attempt. [MeTAPlan](https://arxiv.org/abs/2612.03543v1) tests whether an update helps other actions. | Transfer a small memory between two tasks with different objects. Change grip without warning. Require the robot to use visual evidence to reject an old estimate. Test both gains and harm. |
| Which sensor pays for itself? | [Time-JEPA](https://arxiv.org/abs/2610.23982v1) grounds visual features with synchronized signals. [Tactile-JEPA](https://arxiv.org/abs/2609.24385v1) models spatially organized sensor readings. [IMPULSE](https://arxiv.org/abs/2610.23968v2) uses calibration pushes. | Measure vision alone, normal impulse, added shear, and an explicit physical label under the same training schedule. Charge any extra calibration commands. A better sensor readout matters if it improves a decision. |

## A short reading path through the code

The linked files point to the particular revisions we inspected. Some upstream repositories have changed names. A link records a mechanism, without certifying the entire implementation or reproducing its reported scores.

### 1. Learn a representation a controller can use

[I-JEPA](https://arxiv.org/abs/2301.08243v3) and [V-JEPA](https://arxiv.org/abs/2404.08471v1) predict features of missing image or video regions. Compare their [image training loop](https://github.com/facebookresearch/ijepa/blob/52c1ae95d05f743e000e8f10a1f3a79b10cff048/src/train.py) and [video training loop](https://github.com/facebookresearch/jepa/blob/51c59d518fc63c08464af6de585f78ac0c7ed4d5/app/vjepa/train.py) with the [DROID action training loop](https://github.com/facebookresearch/vjepa2/blob/204698b45b3712590f06245fbfba32d3be539812/app/vjepa_droid/train.py) in [V-JEPA 2](https://arxiv.org/abs/2506.09985v1). The last question is causal for the controller. If the robot sends **this** command, what changes? A representation useful for recognizing a block can still ignore the tiny rotation that determines task success.

- [LeJEPA](https://arxiv.org/abs/2511.08544v3) constrains the feature distribution. See its [projection code](https://github.com/galilai-group/lejepa/blob/c293d291ca87cd4fddee9d3fffe4e914c7272052/lejepa/multivariate/slicing.py). [LeWorldModel](https://arxiv.org/abs/2603.19312v3) gives a compact baseline with a [forecast and goal cost](https://github.com/lucas-maes/le-wm/blob/8edfeb336732b5f3ce7b8b210d0ba370a09e2cac/jepa.py). First check that different actions produce distinguishable forecasts, then check that the differences predict the right outcomes.
- [AD-WM](https://arxiv.org/abs/2609.30264v2) tests action recovery. Its [training code](https://github.com/ad-wm/ad-wm-code/blob/7c27ebfdc4a2ba8e5a16268f2e4aa852fda72144/train.py#L44) and [planning diagnostics](https://github.com/ad-wm/ad-wm-code/blob/7c27ebfdc4a2ba8e5a16268f2e4aa852fda72144/analyze_planner_alignment.py#L906) suggest complementary controls. Can we recover the chosen action from the predicted change? Does a nearly optimal prediction correspond to a nearly optimal physical outcome? Compare [contrastive inverse dynamics](https://github.com/jackboyla/action-contrastive-jepa/blob/2c3716c478690febdeecfbbad2ba8b716c879063/train.py).
- [CALI](https://arxiv.org/abs/2612.07779v1) asks how to retain control information while removing distractors. Keep two tests separate. Move the camera with the physical state fixed, then make a small physical change with the camera fixed. A useful model should ignore the first and detect the second.
- [JEPA4R](https://arxiv.org/abs/2611.19771v1) represents spatial outcomes directly. Its [point-cloud metrics](https://github.com/AIGeeksGroup/JEPA4R/blob/7f6e4ccfe015c912c24d6ef5ed4af99ea9da3890/jepa4r/metrics/pointcloud.py) complement [RoboJEPA’s observation and state losses](https://github.com/facebookresearch/robo_jepa/blob/f93106f5f4a451fd526d51778aa8ab7c852eb824/app/robo_jepa/world_model.py#L1686). For a gripper, measure where the contact occurs as well as the final hand position. Our [DROID evaluation](../../benchmarks/droid/) is an offline trajectory comparison. A physical robot must still execute the path.

### 2. Build the set of choices

| Design | What to inspect | Experiment for Fiber |
| --- | --- | --- |
| Direct actions | [INTACT](https://arxiv.org/abs/2607.26056v2) and its [history wrapper](https://github.com/zju3dv/INTACT-JEPA/blob/f0907464299f29a19844fdcae835f8a47749e5d9/history_policy.py#L45) | Let an inverse policy propose the first path. Add alternatives with the same expected fingertip endpoint. Count useful options under an equal total budget. |
| Structured actions | [Skill-JEPA](https://arxiv.org/abs/2611.26825v1) and its [plan decoder](https://github.com/tcouso/Skill-JEPA/blob/69090036aae5911ff9d85d49c80bf28712e38099/src/policy/plan_decoding_policy.py#L69) | Test whether reaching a corner calls for a coherent sequence such as withdrawing, approaching and pushing again. Use complete sequences for every comparator. |
| Shortcuts | [Fast-JEPA](https://arxiv.org/abs/2611.25927v2), its [deployment code](https://github.com/DeepCybo-PhysAI/Fast-JEPA/blob/6d61766a952e567e4a165553d04d3ffe6b9de9e3/dynagoal/deployment.py) and [ProbeShare](https://arxiv.org/abs/2611.24229v1) | Cache a shared context or estimate nearby forecasts from a few representative paths. Validate rankings at contact boundaries, where a tiny path difference can change the outcome abruptly. |
| Intermediate goals | [H-JEPA](https://arxiv.org/abs/2610.06805v2) and its [hierarchical solver](https://github.com/kevinghst/H-JEPA/blob/3cae9e340b2a9c8e00f2302ed1af8f9e9ab7f7c7/h_jepa/hierarchical_solver.py), [Short Hops, Long Plans](https://arxiv.org/abs/2612.11606v1) and its [graph solver](https://github.com/TalOved1/Short_Hops_WM/blob/8c2828b537a734b54480a3cd5f89f7bea8126c38/short_hops/solver.py) | Give the same short-horizon model a reachable waypoint and measure completion of the original goal. Count commands spent backing away or changing direction. |

Do not conflate the [hierarchical H-JEPA](https://arxiv.org/abs/2610.06805v2) with [Hamiltonian JEPA](https://arxiv.org/abs/2609.33497v1), which separates the evolution of a physical state and the effect of a control in its [predictor](https://github.com/tmz-lab/hjepa/blob/fd4f7de927daa7831a6d51e95e0959a813c13901/hamiltonian_predictor.py#L25). Likewise, [Meta’s TD-JEPA](https://arxiv.org/abs/2510.00739v1) is a reinforcement learning method. The abbreviation in [our D-JEPA experiment](../../benchmarks/decision/) refers to that benchmark’s temporal-distance forecast.

### 3. Learn to compare alternatives

For each proposed first push, imagine continuing from the resulting scene. One continuation might succeed by luck. A different opener might allow six good continuations, making it easier to recover after a small error. [D-JEPA’s selector](https://github.com/NEBULIS-Lab/D-JEPA/blob/39be59d06eb184a24fabf8bfa97c630e68ece842/src/djepa/evaluation/inference.py), [Traj-LeWM’s goal and path terms](https://github.com/XiaodiHuang-code/Traj_LeWM/blob/67577fa27242f6e888f40e399ab3e1b542b1367f/jepa.py#L181) and [Progress-JEPA’s budget loss](https://github.com/HKBU-KnowComp/Progress-JEPA/blob/b4c17ca4649c9bf47272fa66c38da7a684f2a020/losses.py#L407) distinguish three questions. Which option wins? What happens along it? How much time does it leave?

Our [Branch prototype](../../benchmarks/paarbench/branch/) takes the next step. For each of eight opening pushes it learns a compressed picture of immediate and follow-up outcomes around the goal. It gets its training targets from 1,843,200 simulated rollouts. The [registered live test](../../benchmarks/paarbench/branch/protocol.md) includes the simpler predictions that could explain the same gain. A result at move ten does not determine which policy will finish by move 100.

**Why keep the cheap controls?** On [D-JEPA’s independent PushT set](../../benchmarks/decision/), our selector chose 246 successful plans out of 256. The released relational checkpoint chose 223. Direct training gave 245, and using only the proposed commands also gave 245. The candidate pool came from demonstrated paths and preselection. That construction can make a scoring advantage look like evidence for a better visual model.

### 4. Adapt to the material and the task

[Physical grounding](https://arxiv.org/abs/2610.28483v1), [IMPLY](https://arxiv.org/abs/2609.12441v1) and [CALIPER](https://arxiv.org/abs/2609.08250v1) motivate a controlled intervention. Match the scene, vary a hidden property, and ask when movement makes that property visible. [PhysProbe’s simulator](https://github.com/msannikov03/physprobe/blob/f56975d3d0804607f23ab25f568abbd81361344d/physprobe/sim/scene.py) is a useful independent example. [Sparsh](https://arxiv.org/abs/2410.24090v1) and the [Tactile-JEPA implementation](https://github.com/E-Kovtun/tactile/blob/ffb4db04080d98ff6b61dad04ba0bc0a49f8bd28/tactile_ssl/algorithm/xela_jepa.py) show what real contact observations could add. The forces in Fiber’s [grip experiment](../../benchmarks/slip/design.md) are simulator training targets. We have no tension sensor or hardware result.

[AdaJEPA](https://arxiv.org/abs/2606.32026v1) updates a model during planning. Inspect its [trainer](https://github.com/agentic-learning-ai-lab/adajepa/blob/51d8665b7978824bd218decab9e05ddb6eb1f47b/planning/adajepa.py), then compare a [small residual correction](https://arxiv.org/abs/2609.21740v1), [OpTTA](https://arxiv.org/abs/2610.35636v1), and [Unstick’s per-episode memory](https://github.com/jhlee0619/unstick/blob/38bde6dfbe14a08b9fd13a41b40ac7a976465534/unstick/planning/erm.py). These use different assumptions about what can change. [MeTAPlan](https://arxiv.org/abs/2612.03543v1) gives a crucial diagnostic. An update fitted on the action just taken can damage predictions for a different proposed action. Grade those alternatives on held-out simulated branches.

Fiber’s [history swap](../../benchmarks/slip/swap/) isolates one risk. On previously studied puzzles, replacing the actual history with another start at the same grip changed nine-step visual error from 2.02 to 2.12. Changing the grip raised it to 5.90, worse than forgetting at 4.19. Different goals, unknown contact properties and changes between tasks are the next tests. The prior came from twelve observed transitions, so it has a cost.

## Search the index

The three tools use the Python standard library. There are **1,055 paper records** and **89 selected repositories**. Topic labels come from simple keyword rules. A match means the topic appears in a title, abstract or README. The [coverage report](coverage.md) explains the difference between a keyword hit, a paper about a method and a verified experiment.

```bash
python tools/jepa_index.py --titles --topic planning
python tools/jepa_index.py --only papers --topic robot --topic memory --limit 12
python tools/jepa_index.py --only code --topic sensing
python tools/jepa_index.py 2609.24749
python tools/jepa_index.py --check
python tools/jepa_queries.py
python tools/jepa_readmes.py --tag action --tag grip --tag model --tag jepa
python tools/jepa_readmes.py --link 2606.13877
```

The README screen adds 2,443 readable records with [851 further citations](neighbors.jsonl) outside the primary bibliography. It uses its own tags. The tools work offline unless asked to repeat the GitHub queries or verify original Git objects. Search returns paper links with versions and GitHub links with full commit IDs. Multiple topics narrow the result to their intersection. Free text searches the exported metadata. Use `--limit 0` to print every match.
