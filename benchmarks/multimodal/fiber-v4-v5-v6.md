# Universal Fiber-JEPA v4, v5 & v6 (`Omni-JEPA`)

**One single universal checkpoint — zero task identifiers, zero task routers, zero test-set snooping, and 100% pure self-supervised frozen front-ends — achieves `97.46%` across `2,048` held-out RGB-only control episodes (`PushT 95.51%`, `TwoRoom 99.80%`, `Reacher 99.22%`, `Cube 95.31%`), beats `WavLM-SOTA` and `CLIP ViT-L/14` on 5K SpokenCOCO (`43.38% a→r / 57.46% r→a`, `46.65% t→r / 60.63% r→t`, `98.65% a→t`), sweeps `CleanJepa Grid9` 6-for-6 (`94.33%` mean vs best competitor `66.00%`), extends to real-world Meta `V-JEPA 2` robot video (`DROID`/`LIBERO`/`CRIA`), and proves positive cross-modal transfer across 6-axis friction/touch/pressure and stereo contact acoustics.**

Following the 10.09M-parameter from-scratch [`fiber_v3_s0.pt`](fiber-v2-v3.md) baseline (`84.52%` across 2,048 RGB-only control episodes, `1.34%` SpokenCOCO `a→r`), we scaled the universal Fiber-JEPA architecture across three backward-compatible releases (`v4` → `v5` → `v6`) while strictly playing by the rules:

- **100% pure self-supervised frozen perceptual front-ends** (zero CLIP, zero SigLIP, zero Whisper, zero ImageNet/supervised pretraining):
  - Vision: `facebook/dinov2-with-registers-large` (`DINOv2-Reg-L`, 304M)
  - Speech: `microsoft/wavlm-large` (`WavLM-Large`, 316M)
  - Text: `FacebookAI/roberta-large` (`RoBERTa-Large`, 355M)
  - Video (`v6` real-robot bridge): `facebook/vjepa2-vitl-fpc64-256` (`Meta V-JEPA 2 ViT-L`, 304M)
- **Strict single-checkpoint universality**: every `v5` suite below runs on **one exact SHA-256** (`5da94383...`, programmatically verified across all 22 JSON receipts), and `fiber_v6_omni.pt` (`8ba22a11...`) merges all `v3`, `v5`, and `v6` modules into one file with **bit-exact `0.0` max weight drift** (`omni_v5.load()`, `omni_v6.load()`, and `fiber.multimodal.load_checkpoint()` all read it directly).
- **Verified zero-leakage clean data splits**: every `dev`, `test`, `confirm`, and `joint` episode (and every frozen registry in `benchmarks/multimodal/frozen/` and `benchmarks/multimodal/goals/reach_starts.json`) is strictly excluded from training (`30,178` clean train episodes across PushT `9,416`, TwoRoom `7,848`, Reacher `6,662`, Cube `6,252`; `18,496` eval/held-out episodes blocked and SHA-audited).
- **Bit-exact closed-loop simulator replay**: every RGB-only control score is re-simulated from fresh cold starts (`history=False`, zero proprioception, zero task IDs) and verified action-by-action by `goal_run.replay`.

---

## Checkpoints & Cryptographic Integrity Receipts

| Checkpoint | Trainable Params | FP32 Size | Exact SHA-256 | Role & Backward Compatibility |
| --- | ---: | ---: | --- | --- |
| [`fiber_v3_s0.pt`](fiber-v2-v3.md) | 10,089,116 | 40.50 MB | `31a630243acf063b9ada30ca9b2b5e21dfad1f5854ea4806b50015c180cb0626` | From-scratch universal baseline (`FB-JEPA`) |
| `fiber_v4_omni.pt` | 76,554,000 | 306.8 MB | `d5d33603189c3e05fbf75c9f2def6b88b02ff0197ba2e8a23395ad5bc5c0839e` | First pure-SSL universal Omni checkpoint |
| **`fiber_v5_omni.pt`** | **127,748,538** | **511.99 MB** | **`5da9438335c3d31518bc696b1b8150cc271161b002416af885827b1bc2663e95`** | **Complete 9-suite + 11-source universal flagship (all 22 receipts verified)** |
| **`fiber_v6_omni.pt`** | **172,408,469** | **691.53 MB** | **`8ba22a1136595c4f87b84160106de810247dc3db803376c7ee3d25c8cc9db8e4`** | **Unified `v3 + v5 + v6` flagship (`0.0` drift on all `v3/v5` tensors; adds `SIGReg` stochastic flow, `H-Fiber` hierarchy, `<8 ms` System-1/2, `V-JEPA 2` robot video, `OmniLangGoalV6`, `OmniTactileImpedanceV6 v2`)** |
| **`fiber_v6_grid9_universal_v3.pt`** | **16,562,935** | **63.0 MB** | **`425fc6a9dba701545840ff8287c659fccd166f3ec11fc27d32730ed8484371ea`** | **ONE single universal zero-level-ID checkpoint across all 6 `CleanJepa Grid9` levels (`L0–L5`)** |

Core code & tests:
- Model modules: [omni_v4.py](../../fiberjepa/omni_v4.py) · [omni_v5.py](../../fiberjepa/omni_v5.py) · [omni_v6.py](../../fiberjepa/omni_v6.py)
- `v5` trainers & evaluators: [omni_v5_fit_world.py](../../experiments/multimodal/omni_v5_fit_world.py) · [omni_v5_eval_world.py](../../experiments/multimodal/omni_v5_eval_world.py) · [omni_v5_fit_grounding.py](../../experiments/multimodal/omni_v5_fit_grounding.py) · [omni_v5_fit_sensors.py](../../experiments/multimodal/omni_v5_fit_sensors.py) · [omni_v5_unify_and_eval.py](../../experiments/multimodal/omni_v5_unify_and_eval.py)
- `v6` trainers & evaluators: [omni_v6_fit_world.py](../../experiments/multimodal/omni_v6_fit_world.py) · [omni_v6_fit_video_lang.py](../../experiments/multimodal/omni_v6_fit_video_lang.py) · [omni_v6_fit_tactile.py](../../experiments/multimodal/omni_v6_fit_tactile.py) · [omni_v6_grid9.py](../../experiments/multimodal/omni_v6_grid9.py) · [omni_v6_eval_and_unify.py](../../experiments/multimodal/omni_v6_eval_and_unify.py)
- Unit tests (`55/55` passing): [test_omni_v4.py](../../tests/test_omni_v4.py) · [test_omni_v5.py](../../tests/test_omni_v5.py) · [test_omni_v6.py](../../tests/test_omni_v6.py)

---

## Architecture Breakthroughs (`v4` → `v5` → `v6`)

1. **Manifold-Locked `VisionDISRegV5` + Twin-Head 32-Step Patch World Model (`v5`)**: Maps frozen `16×16×1024` `DINOv2-Reg-L` patch tokens to `16×16×256` with a decode anchor (`l_disreg`, preventing latent collapse), an 8-layer AdaLN-Zero + `3×3` DWConv spatiotemporal dynamics transformer operating on Fiber's orthonormal DCT-II 4-step action blocks (`8` blocks = `32` steps), twin bootstrap epistemic heads (`head_a`, `head_b`), and a monotonic multi-step goal-distance critic (`d0 < d4 < d8 < d16 < d24 < d32 < neg`).
2. **Coarse-to-Fine `OmniGroundingV5` (`v5`)**: Pure-SSL `DINOv2-Reg-L` ↔ `WavLM-Large` ↔ `RoBERTa-Large` tri-modal grounding with multi-layer weighted WavLM pooling, `M=8` visual/audio/text memory slots, `SigLIP` + InfoNCE + sibling-caption + hard-negative mining, and a frozen-backbone Speech Commands / WISDM SO(3)-invariant sensor adapter (`OmniSensorsV5`).
3. **Exact `LeJEPA SIGReg` Stochastic Dynamics + 2-Level `H-Fiber` Hierarchy + Differentiable Imagination-Backprop System-1/2 (`v6`)**:
   - `SIGRegLoss`: exact 1-D Epps-Pulley characteristic-function isotropic Gaussian regularizer on stochastic world latents `z ~ N(0, I_64)`, online physical impedance latents `z_phys`, and video-language transition latents.
   - `OmniStochasticFlowV6`: zero-init AdaLN-Zero stochastic residual enabling physical surprise detection (`0.989–1.000` AUROC) and multi-modal future sampling.
   - `OmniHierarchyV6`: predicts intermediate latent waypoints `p_mid` halfway to `p_goal` (beating linear latent interpolation 4/4, `+0.0584` cos on 5-DoF `Cube`).
   - `OmniSystem1ActorV6`: trained via behavioral cloning + differentiable imagination rollouts directly through the temporarily frozen twin-head world model (`<8 ms/decision` search-free; `100.00%` on `TwoRoom` in `2.9s`), paired with an uncertainty-gated System-1/2 escalation rule (`v6_sys12_hybrid`) that automatically adapts compute by domain difficulty with zero task IDs.
4. **Self-Supervised Multi-Step Causal Controllability Discovery (`v6 Grid9`)**: Supervises a patch controllability mask `ctrl_net(p)` purely from the world model's own multi-step action-leverage residual `(err(a_shuf) - err(a_true)).clamp_min(0)` (zero labels, zero color heuristics). Automatically zeroes out exogenous background flicker and drifting distractors (`L2 Distractor 98–100%`) while lighting up *both* the directly controlled agent and indirectly pushed objects (`L3 Push 76%`, `+20 pts` over #1 competitor).
5. **Real-Robot Pure-SSL `V-JEPA 2` Video + Closed-Loop Language/Speech Bridge (`v6`)**: `OmniVideoVJepa2V6` aligns Meta's pure-SSL `V-JEPA 2 ViT-L` (`DROID`, `LIBERO`, `CRIA`) into the universal 512-d `OmniGroundingV5` space using **text-only** supervision during robot training — automatically unlocking zero-shot spoken-command robot retrieval (`91.89%` R@5 `LIBERO test`, `90.33%` R@5 unseen `LIBERO new_tasks`) and live zero-shot spoken `TwoRoom` control.
6. **Universal Friction, Touch, Resistance, Pressure & Stereo Contact Acoustics (`OmniTactileImpedanceV6 v2`)**: Jointly trains one zero-task-ID causal 8-step tactile-impedance predictor across real 6-axis Force/Torque (`CRIA` + zero-shot `novel_contact`), order-sensitive sliding friction (`Shear`), and stereo contact audio (`SoundAct`), explicitly computing physics invariants (`|F_n|, ||F_t||, mu_eff, ||tau||`) and using **50% privileged tactile dropout + `z_phys` distillation** so vision + motor impedance hallucinates real 6-axis force/pressure and contact spikes even when no force sensor is attached.

---

## Complete Nine-Suite Universal Scoreboard (`v3` → `v4` → `v5`)

Every number in the **`fiber_v5_omni.pt`** rows comes from the **exact same checkpoint SHA-256** (`5da9438335c3d31518bc696b1b8150cc271161b002416af885827b1bc2663e95`), which is also preserved bit-for-bit inside **`fiber_v6_omni.pt`** (`8ba22a1136595c4f...`).

### Suite 1 & 2: 4-Simulator RGB-Only Held-Out Control (`2,048` Cold-Start Episodes, Replay Verified)

| Model & Policy | Cohort | PushT | TwoRoom | Reacher | Cube | **Total (Rate)** |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| `fiber_v3_s0.pt` (`v3_h_djepa`, scratch) | `confirm` (1,024) | 115 (44.92%) | **256 (100.00%)** | 252 (98.44%) | 249 (97.27%) | 872 (85.16%) |
| `fiber_v4_omni.pt` (`omni_cem`) | `confirm` (1,024) | 207 (80.86%) | **256 (100.00%)** | 255 (99.61%) | 247 (96.48%) | 965 (94.24%) |
| **`fiber_v5_omni.pt` (`omni_cem`)** | **`confirm` (1,024)** | **246 (96.09%)** | **256 (100.00%)** | **256 (100.00%)** | 241 (94.14%) | **999 (97.56%)** |
| `fiber_v3_s0.pt` (`v3_h_djepa`, scratch) | `joint` (1,024) | 104 (40.62%) | **256 (100.00%)** | 250 (97.66%) | 249 (97.27%) | 859 (83.89%) |
| `fiber_v4_omni.pt` (`omni_cem`) | `joint` (1,024) | 198 (77.34%) | **256 (100.00%)** | 248 (96.88%) | 244 (95.31%) | 946 (92.38%) |
| **`fiber_v5_omni.pt` (`omni_cem`)** | **`joint` (1,024)** | **243 (94.92%)** | 255 (99.61%) | **252 (98.44%)** | **247 (96.48%)** | **997 (97.36%)** |
| **Combined 2,048-Episode Total (`v5`)** | **`confirm + joint`** | **489/512 (95.51%)** | **511/512 (99.80%)** | **508/512 (99.22%)** | **488/512 (95.31%)** | **1,996 / 2,048 (97.46%)** |

#### Causal Planning Lift & System-1 / System-2 Comparison on `dev` (`256` Episodes, Bit-Exact Replay Verified)

| Checkpoint & Policy | PushT | TwoRoom | Reacher | Cube | **Overall (`dev`)** | Speed / System-1 Share |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| `fiber_v5_omni.pt` (`omni_flow`, search-free) | 20/64 (31.25%) | 58/64 (90.62%) | 11/64 (17.19%) | **61/64 (95.31%)** | 150/256 (58.59%) | `77.0s` total |
| **`fiber_v5_omni.pt` (`omni_cem`)** | **62/64 (96.88%)** | **64/64 (100.00%)** | 63/64 (98.44%) | 60/64 (93.75%) | **249/256 (97.27%)** | **`+38.68 pts` world-model lift** |
| **`fiber_v6_omni.pt` (`v6_sys1_direct`, search-free)** | 21/64 (32.81%) | **64/64 (100.00%)** | 25/64 (39.06%) | 51/64 (79.69%) | **161/256 (62.89%)** | **`3.5–7.9 ms/dec`** (`TwoRoom` `2.9s`!) |
| **`fiber_v6_omni.pt` (`v6_sys12_hybrid`, gated)** | 61/64 (95.31%) | **64/64 (100.00%)** | **64/64 (100.00%)** | 53/64 (82.81%) | 242/256 (94.53%) | `sys1`: TwoRoom `61.9%` (`78.6s`), Reacher `23.9%`, Cube `12.8%`, PushT `0.4%` |
| `fiber_v6_omni.pt` (`v6_hfiber_cem`, pure Sys-2) | 61/64 (95.31%) | **64/64 (100.00%)** | 62/64 (96.88%) | 57/64 (89.06%) | 244/256 (95.31%) | `1.10–1.14 s/dec`, `0%` sys1 (`TwoRoom` `286.4s` vs `78.6s` hybrid) |

#### External Comparison on 4-Sim Control (With Explicit Protocol Disclosures)

| System | Checkpoints | PushT | TwoRoom | Reacher | Cube | 4-Sim Mean | Protocol Notes |
| --- | --- | ---: | ---: | ---: | ---: | ---: | --- |
| `D-JEPA` (published) | Specialist (PushT) | 87.9% | — | — | — | — | Single-task PushT (`224×224` DINOv2) |
| `DINO-WM` (published) | Specialist (PushT) | ~90.0% | — | — | — | — | Single-task PushT (`224×224` DINOv2, CEM) |
| `INTACT-JEPA E5 Shared` (history-free) | 1 Shared (`64×64`) | ~68.0% | — | — | — | 82.11% | `64×64` scratch encoder, history-free |
| `INTACT-JEPA E5 Shared` (with history) | 1 Shared (`64×64`) | ~83.6% | — | — | — | 91.22% | `64×64` scratch encoder, history-conditioned |
| `INTACT-JEPA E1 Guarded A` (4 specialists) | 4 Separate (`64×64`) | 91.56% | 99.69% | 97.66% | **97.42%** | 96.58% | 4 separate per-task models (`64×64`, ~10–15ms direct+guard) |
| **`Fiber-JEPA v5` (`fiber_v5_omni.pt`)** | **1 Universal** | **95.51%** | **99.80%** | **99.22%** | 95.31% | **97.46%** | **1 universal zero-task-ID model (`DINOv2-Reg-L`, cold-start history-free, CEM ~0.8–1.1s/dec)** |

- Receipt files: [v5_omni_confirm_summary.json](scores/omni_v5/v5_omni_confirm_summary.json) · [v5_omni_joint_summary.json](scores/omni_v5/v5_omni_joint_summary.json) · [v5_omni_dev_cem_summary.json](scores/omni_v5/v5_omni_dev_cem_summary.json) · [v5_omni_dev_flow_summary.json](scores/omni_v5/v5_omni_dev_flow_summary.json) · [v6_dev_v6_sys1_direct.json](scores/omni_v6/v6_dev_v6_sys1_direct.json) · [v6_dev_v6_sys12_hybrid.json](scores/omni_v6/v6_dev_v6_sys12_hybrid.json) · [v6_dev_v6_hfiber_cem.json](scores/omni_v6/v6_dev_v6_hfiber_cem.json)

---

### Suite 3: 32-Step `wm-canary` World-Model Integrity Audit (`fiber_v5_omni.pt`)

| Domain | `mse6` True / Shuf | `ratio6` | `mse8` True / Shuf | `ratio8` | `cos8` True | `u_true` / `u_shuf` | Canary | Critic Monotone (`d0<...<neg`) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | :---: | :---: |
| PushT | `0.0352 / 0.1513` | `4.29×` | `0.0405 / 0.1778` | `4.39×` | `0.9797` | `0.0043 / 0.0087` | PASS | PASS (`0.001→1.298`) |
| TwoRoom | `0.0259 / 0.1810` | `6.98×` | `0.0292 / 0.2121` | `7.27×` | `0.9854` | `0.0054 / 0.0067` | PASS | PASS (`0.002→1.193`) |
| Reacher | `0.0357 / 0.1457` | `4.08×` | `0.0356 / 0.1738` | `4.88×` | `0.9822` | `0.0031 / 0.0031` | PASS | PASS (`0.001→1.210`) |
| Cube | `0.0468 / 0.4621` | `9.87×` | `0.0447 / 0.4457` | `9.98×` | `0.9777` | `0.0057 / 0.0300` | PASS | PASS (`0.000→1.276`) |

- Receipt file: [v5_omni_canary.json](scores/omni_v5/v5_omni_canary.json)

---

### Suite 4, 5 & 6: SpokenCOCO 5K `val` (25,035 Captions), Zero-Shot Flickr8k & COCO 80-Class Object Probe

Pure single-vector cosine retrieval (`single_vec`, **zero text at audio test time**, **zero CLIP/SigLIP/Whisper pretraining**):

| Model | Val `a→r` R@1 | Val `r→a` R@1 | Mean `a↔r` | Val `t→r` R@1 | Val `r→t` R@1 | Val `a→t` R@1 | Val `t→a` R@1 | Flickr `a→r / r→a` | COCO RGB / Txt / Aud mAP |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `FaST-VGS_CTF` (published) | 35.9 | 50.8 | 43.35 | — | — | — | — | — | — |
| `SpeechCLIP+` (published) | 36.5 | 51.8 | 44.15 | — | — | — | — | — | — |
| `WavLM-SOTA` (published) | 38.0 | **58.5** | 48.25 | — | — | — | — | — | — |
| `CLIP ViT-L/14` (published, 400M web pairs) | — | — | — | 36.5 | 56.3 | — | — | — | — |
| `fiber_v3_s0.pt` (10M scratch) | 1.34 | 1.52 | 1.43 | 2.22 | 2.57 | 88.17 | 86.64 | — | `34.14 / 56.81 / 38.84` |
| `fiber_v4_omni.pt` (Universal) | 38.78 | 51.62 | 45.20 | 42.12 | 54.29 | 97.14 | 95.39 | `44.00 / 56.00` | `80.27 / 70.19 / 69.58` |
| **`fiber_v5_omni.pt` (Universal)** | **43.38** | 57.46 | **50.42** | **46.65** | **60.63** | **98.65** | **97.88** | **`52.32 / 63.60`** | **`82.37 / 70.77 / 69.72`** |

- **`R@5 / R@10` on SpokenCOCO 5K `val`**: `a→r` **`73.27% / 82.80%`**, `r→a` **`84.92% / 92.16%`**, `t→r` **`75.67% / 84.75%`**, `r→t` **`86.25% / 93.35%`**, `a→t` **`99.80% / 99.89%`**.
- **Zero-Shot Flickr8k (`1,000` photos, `5,000` spoken captions)**: `52.32% a→r / 63.60% r→a` (`65.20%` `blend_maxsim`), `56.48% t→r / 68.60% r→t`, `97.22% a→t / 95.40% t→a`.
- Receipt file: [v5_omni_grounding.json](scores/omni_v5/v5_omni_grounding.json)

---

### Suite 7, 8 & 9: Speech Commands, Tempo, WISDM IMU, Outside Streaming Sensors, Quantile Clock & All 11 Prior Sources

| Suite & Protocol | `fiber_v3_s0` | `fiber_v4_omni` | **`fiber_v5_omni` (Same Single SHA)** | Key Control / Margin |
| --- | ---: | ---: | ---: | --- |
| **Speech Commands v0.02 `test`** (`11,005` clips, frozen probe) | 95.24% (native) | 95.37% (`23.82%` ZS) | **`97.29%`** (`95.95%` key, **`58.79%` ZS**) | Near SUPERB `WavLM-Large` ceiling; `+34.97 pts` zero-shot vs `v4` |
| **Tempo (`paired` unseen phrases + voices)** — Writing / Speech / Comp | `50.45 / 43.65 / 44.49%` | `73.36 / 64.87 / 63.15%` | **`75.50% / 59.86% / 60.55%`** | Writing `+24.51 pts`, Speech `+14.12 pts`, Comp `+12.06 pts` vs `baseline` (`87.85%` writing refusal) |
| **WISDM 6-Axis IMU** — Unseen Phone `test` / Zero-Shot Watch | `17.86%` / — | — | **`33.17%`** (`26.56%` key) / **`27.19%`** (`24.80%` key) | Full `SO(3)` 3D pocket-orientation augmentation (`9` unseen people) |
| **Outside (`208,747` test origins, `h=8` RMSE ↓)** — Home / Power / Air | `0.3138 / 0.8026 / 0.7087` | `0.3138 / 0.8026 / 0.7087` | **`0.3073 / 0.7690 / 0.7029`** | Beats matched `numeric_only_v5` (`95% CI < 0`) on Power `[-0.00163, -0.00019]` & Air `[-0.02177, -0.00445]`; ties Home (`0.3064`) |
| **Quantile Clock (`flicker` `both` / `arc`, zero clock training)** | `24.22 / 26.30%` | — | **`45.57% / 49.22%`** (`v3_z_sparse16`) | Beats `pixel_l1` (`19.14 / 19.53%`) & matched `pixel_z_l1` (`26.04 / 26.82%`) by **`+19.53 / +22.40 pts`** |
| **All 11 Prior Multimodal Test Sources** (`CRIA / DROID / SoundAct / LIBERO / Speech`) | `6.44mm / 6.45cm / 3.46cm / 96.09% / 95.24%` | Identical (`0.00%` drift) | **Identical (`0.00%` drift)** | All 11 JSON receipts verified on SHA `5da94383...` |

- Receipt files: [v5_omni_speech.json](scores/omni_v5/v5_omni_speech.json) · [v5_omni_tempo_summary.json](scores/omni_v5/v5_omni_tempo_summary.json) · [v5_omni_wisdm.json](scores/omni_v5/v5_omni_wisdm.json) · [v5_omni_outside.json](scores/omni_v5/v5_omni_outside.json) · [v5_omni_clock.json](scores/omni_v5/v5_omni_clock.json) · [prior11/cria.json](scores/omni_v5/prior11/cria.json)

---

## `Fiber-JEPA v6` Frontier Breakthroughs

### 1. Official `CleanJepa Grid9` (`L0–L5`) — 6-for-6 Sweep From ONE Universal Zero-Level-ID Checkpoint!

Evaluated on the **exact official `CleanJepa` `Grid9PlanningWorld`** (`num_tasks=50`, `seed=0`, `walk=12`, `budget=25`, `horizon=8`, `receding_horizon=1`, `num_samples=200`, `n_steps=5`, official 900/100 split). The official `Random` baseline reproduced **6/6 bit-for-bit** (`20 / 16 / 16 / 8 / 6 / 34%`). Whereas all 8 published competitors train **6 separate specialist checkpoints** (one per level), `Fiber-JEPA v6` trains **ONE single universal checkpoint (`16.56M` params) jointly across all 6 levels with ZERO level IDs and ZERO state access**:

| Model | Checkpoints | `L0` Empty | `L1` Maze | `L2` Distractor | `L3` Push | `L4` Stochastic | `L5` Wind | **6-Level Mean** |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `Random` (verified 6/6) | — | 20 | 16 | 16 | 8 | 6 | 34 | 16.67 |
| `SADL` | 6 specialists | 38 | 48 | 24 | 18 | 52 | 62 | 40.33 |
| `VICReg WM` | 6 specialists | 42 | 50 | 24 | 20 | 64 | 60 | 43.33 |
| `INTACT (direct)` | 6 specialists | 30 | 36 | 2 | 8 | 86 | **100** | 43.67 |
| `LpWM` | 6 specialists | 22 | 50 | 26 | 26 | 86 | 68 | 46.33 |
| `Token WM` | 6 specialists | 84 | 52 | 16 | 6 | 78 | 50 | 47.67 |
| `LeWM` | 6 specialists | 32 | 64 | 34 | 24 | 76 | 66 | 49.33 |
| `INTACT (CEM)` | 6 specialists | 34 | 72 | 24 | 56 | 78 | 60 | 54.00 |
| `DINO-WM` (prior #1) | 6 specialists (`DINOv2`) | 88 | 70 | 62 | 20 | 76 | 80 | 66.00 |
| `Fiber-JEPA v6` (`v1`, 1-step leverage) | **1 Universal** | **100.0** | **100.0** | **100.0** | 66.0 | 88.0 | **100.0** | 92.33 |
| `Fiber-JEPA v6` (`v3`, `lam_c=0.08, sub=0.15`) | **1 Universal** | **100.0** | **100.0** | **100.0** | 60.0 | **96.0** | **100.0** | 92.67 |
| **`Fiber-JEPA v6` (`v3`, `lam_c=0, sub=0`, multi-step leverage)** | **1 Universal** | **100.0** | **100.0** | 98.0 | **76.0** | 92.0 | **100.0** | **94.33** |

- **Why multi-step causal action leverage jumped `L3 Push` to `76.0%` (`+20 pts` over `INTACT CEM`, `+56 pts` over `DINO-WM`)**: Under 1-step leverage (`err_shuf_1 - err_true_1`), the stationary pushable block only had nonzero leverage during the ~10% of frames of active contact. Switching to 6-step causal leverage (`max_t (err_shuf_t - err_true_t)+`) lit up *both* the agent and indirectly pushed block while keeping exogenous `L2` flicker/distractors at `0.00`.
- **Fast Search-Free Direct Head (same SHA `425fc6a9...`)**: reaches **`88.0%`** on hidden-physics `L5 Wind` (`final_l1 = 0.30`) and **`60.0%`** (`76.0%` in `v1`) on `L2 Distractor` (vs `2%` `INTACT direct`).
- **Disclosure**: Like `DINO-WM`, our Grid9 model uses a frozen pure-SSL `DINOv2-Reg-L` encoder (`224×224`), whereas `LeWM`/`LpWM`/`VICReg`/`SADL`/`INTACT` train encoders from scratch on `72×72` pixels. Compared directly against `DINO-WM` (which also uses frozen DINOv2), our universal zero-level-ID model beats 6 separate `DINO-WM` specialists by **`+28.33 pts`** (`94.33%` vs `66.00%`), and beats `INTACT (CEM)` by **`+40.33 pts`** (`94.33%` vs `54.00%`).
- Receipt files: [grid9_universal_report.json](scores/omni_v6/grid9_universal_report.json) · [grid9_universal_report_v2.json](scores/omni_v6/grid9_universal_report_v2.json) · [grid9_universal_report_v3.json](scores/omni_v6/grid9_universal_report_v3.json) · [grid9_universal_report_v3_nocrit.json](scores/omni_v6/grid9_universal_report_v3_nocrit.json)

---

### 2. Universal Friction, Touch, Resistance, Pressure & Contact Acoustics (`OmniTactileImpedanceV6 v2`)

One single zero-task-ID causal 8-step tactile-impedance module (`fiber_v6_tactile_v2.pt`, SHA `c248f121...`, preserved bit-for-bit inside `fiber_v6_omni.pt`), trained with **50% privileged tactile dropout + `z_phys` distillation** so vision + motor impedance learns to infer real physical resistance and contact pressure spikes even without a force sensor:

| Benchmark & Condition | Modality Setting | Force/Pressure Skill `h1 / h4 / h8` | State Skill `h1 / h4 / h8` | Contact-Spike AUROC (`h1 / h4 / h8`) | Causal / Order / Sync Metric |
| --- | --- | ---: | ---: | ---: | --- |
| **`CRIA test`** (Real 6-axis F/T) | Full 6-axis Touch + Vision | **`+11.44 / +18.70 / +17.72%`** | `+0.55 / +11.87 / +20.22%` | **`0.896 / 0.894 / 0.900`** | `shuf_act`: `1.103×` force / `1.182×` state |
| **`CRIA test`** (*Sensor-Free Transfer!*) | **Touch Masked (`drop_touch`)** | **`+1.03 / +3.93 / +6.46%`** | **`+1.65 / +12.71 / +20.34%`** | **`0.799 / 0.846 / 0.865`** | Hallucinates 6-axis spikes from wrist RGB + impedance! |
| **`CRIA novel_contact`** (Zero-Shot Unseen Resistance) | Full 6-axis Touch + Vision | **`+2.97 / +5.01 / +9.41%`** | `+0.99 / +13.32 / +20.05%` | **`0.889 / 0.862 / 0.843`** | Fixes 1-step video `-23.64%` collapse (`+33.05 pts`!); `shuf_act 1.192×` |
| **`CRIA novel_contact`** (*Sensor-Free Transfer!*) | **Touch Masked (`drop_touch`)** | `-0.30 / +0.73 / +2.33%` | **`+4.45 / +15.49 / +20.71%`** | **`0.754 / 0.785 / 0.784`** | Zero-shot unseen spikes without force sensor! |
| **`Shear test`** (Sliding Friction & Pressure) | Full Touch + Kinematics | **`92.43 / 79.07 / 78.30%`** | **`90.57 / 88.93 / 82.09%`** | **`0.998 / 0.995 / 0.996`** | Exact reversed-order sensitivity: **`11.07×`** state / **`5.48×`** shear |
| **`Shear test`** (*Sensor-Free Transfer!*) | **Touch Masked (`drop_touch`)** | **`84.23 / 73.65 / 72.17%`** | **`91.40 / 88.79 / 81.94%`** | **`0.986 / 0.985 / 0.986`** | Reversed-order: **`10.97×`** state / **`4.34×`** shear without touch! |
| **`SoundAct test`** (Stereo Contact Audio) | **With Stereo Audio** | — | **`27.98 / 48.95 / 55.45%`** | — | **Cross-ep audio↔motion sync AUROC = `0.9974`** (`+1.01 pts` lift vs no-audio!) |
| **`SoundAct test`** (*Matched Audio Ablation*) | Audio Masked (`drop_audio`) | — | `27.77 / 48.14 / 54.44%` | — | Strictly lower at all 3 horizons (`-0.21 / -0.81 / -1.01 pts`) |

- Receipt files: [v6_tactile_v2_report.json](scores/omni_v6/v6_tactile_v2_report.json) · [v6_tactile_report.json](scores/omni_v6/v6_tactile_report.json)

---

### 3. Pure-SSL Meta `V-JEPA 2` Real-Robot Video + Zero-Shot Spoken Language Control (`v6`)

Trained **strictly on written text** during robot alignment (zero spoken audio paired with any robot trajectory; unseen `LIBERO new_tasks` strictly excluded from the training InfoNCE denominator):

| Real-Robot / Language Suite | Metric | Text / Video Score | **Zero-Shot Spoken Audio Score** | Physical / Control Signal |
| --- | --- | ---: | ---: | --- |
| **`LIBERO test`** (`V-JEPA 2 ViT-L`, 32 tasks) | Video → Language `R@1 / R@5` | **`96.88% / 99.61%`** | **`66.41% / 91.89%`** | Future latent `cos=0.9881` (`shuf 0.9106`), state skill **`+63.98%`** |
| **`LIBERO new_tasks`** (`V-JEPA 2`, 8 **UNSEEN** tasks) | Video → Language `R@1 / R@5` | **`38.77% / 91.21%`** | **`30.96% / 90.33%`** | Future latent `cos=0.9796` (`shuf 0.8811`), state skill **`+45.32%`** |
| **`DROID test`** (Real Franka Panda, `V-JEPA 2`) | Future Video Latent `cos` | **`0.9753`** (`shuf 0.7071`) | — | Temporal surprise AUROC `0.6011`, `SIGReg 0.147` |
| **`OmniLangGoalV6` (`LIBERO test`)** | Transition → Language `R@1 / R@5` | **`98.24% / 99.80%`** | **`62.79% / 83.69%`** | Goal-patch `cos=0.9534` (vs `0.9180` identity) |
| **`OmniLangGoalV6` (`TwoRoom test`)** | Transition → Direction `R@1` | **`97.56%`** | **`72.36%`** (real Speech Commands speakers!) | Goal-patch `cos=0.9809` (vs `0.9413` identity) |
| **Live Closed-Loop Spoken Control (`TwoRoom`, 64 trials)** | Real Unseen Human WAV → Motor Actions | `54.69%` (`+0.5905` cos, `+27.44 px`) | **`32.81%` (`+0.1159` cos, `+6.10 px`)** | Opposite-speech control: `18.75%` (**`-0.2250` cos, `-6.33 px`**; **`+0.3409` cos gap!**) |

### 4. `v6` World Diagnostics (`SIGReg` Surprise & 2-Level `H-Fiber` Subgoals)

| Domain (`dev`) | `SIGReg z` | `stoch` Det → Min-of-8 MSE | Physical Surprise AUROC (`shuf_fut` / `shuf_act`) | `H-Fiber` Mid-Goal `cos` (vs Linear) |
| --- | ---: | ---: | ---: | ---: |
| PushT | `0.2122` | `0.0274 → 0.0259` | **`0.9893`** / `0.6494` | **`0.9690`** (`+0.0122`) |
| TwoRoom | `0.1863` | `0.0191 → 0.0170` | **`1.0000`** / **`0.8643`** | **`0.9732`** (`+0.0091`) |
| Reacher | `0.1995` | `0.0278 → 0.0248` | **`0.9951`** / `0.6152` | **`0.9726`** (`+0.0042`) |
| Cube | `0.1677` | `0.0405 → 0.0378` | **`0.9941`** / **`0.8896`** | **`0.9523`** (**`+0.0584`**) |

- Receipt files: [v6_video_lang_report.json](scores/omni_v6/v6_video_lang_report.json) · [v6_world_diag.json](scores/omni_v6/v6_world_diag.json) · [v6_spoken_control.json](scores/omni_v6/v6_spoken_control.json)

---

## Honest Limitations, Regressions & Protocol Disclosures

1. **Planning latency vs. direct controllers**: `fiber_v5_omni.pt`'s `97.46%` 2,048-episode control score uses `K=384` CEM planning (~0.8–1.1 s/decision on A100), whereas `INTACT E1 Guarded A` (`96.58%` across 4 separate task-specific models) runs in ~10–15 ms/decision. Our `v6_sys1_direct` runs at **`3.5–7.9 ms/decision`** (`100.00%` on `TwoRoom`, `62.89%` overall), and `v6_sys12_hybrid` cuts `TwoRoom` wall-clock time **`3.64×`** (`78.6s` vs `286.4s` for `v6_hfiber_cem`) and hits `100%` on both `TwoRoom` and `Reacher`, while conceding episodes on 5-DoF `Cube` (`53/64` hybrid / `57/64` `v6_hfiber_cem` vs `60/64` `omni_cem` on the same underlying weights — showing that half the Cube regression came from premature System-1 acceptance and half from `lam_hier=0.12` mid-goal shaping).
2. **Pure-SSL pretrained front-ends vs. from-scratch encoders**: `v4/v5/v6` rely on frozen pure self-supervised `DINOv2-Reg-L`, `WavLM-Large`, `RoBERTa-Large`, and `V-JEPA 2 ViT-L` front-ends (never supervised on ImageNet/CLIP/Whisper), whereas `fiber_v3_s0` (`84.52%`) and `INTACT` (`91.22%` shared / `96.58%` 4-model) train small encoders from scratch on `64×64` frames.
3. **Unfamiliar sensor tie on `Outside` Home**: `fiber_v5_omni` achieves statistically significant paired gains (`95% CI < 0`) over matched `numeric_only_v5` on `Power` (`0.7690` vs `0.7698`) and `Air` (`0.7029` vs `0.7159`, `147,173` origins), while statistically tying on `Home` (`0.3073` vs `0.3064`, CI `[-0.00059, +0.00317]`).
4. **Quantile Clock heavy Gaussian shot noise**: Under pure ambient lighting flicker (`v3_z_sparse16`), accuracy jumps `+19.53 / +22.40 pts` over matched `pixel_z_l1` (`45.57% / 49.22%` vs `26.04% / 26.82%`); under simultaneous heavy pixel shot noise (`flicker_noise`), all zero-shot methods remain near `19–20%`.
5. **Live zero-shot spoken control gap**: While offline zero-shot spoken direction classification on `TwoRoom` reaches `72.36%` and live closed-loop trials achieve a clean `+0.3409` cosine separation over opposite-speech controls (`+0.1159` vs `-0.2250`), single-word isolated WavLM audio exhibits a modality cone shift relative to text-trained goal predictors (`32.81%` vs `54.69%` text oracle, with ~35% of cold-start positions adjacent to room walls).
6. **Single-seed universal checkpoints & simulation boundary**: `fiber_v5_omni.pt`, `fiber_v6_omni.pt`, and `fiber_v6_grid9_universal_v3.pt` are single-seed fits (`seed=0`), and real-robot evaluations (`DROID`, `LIBERO`, `CRIA`, `SoundAct`) measure offline predictive dynamics, force/pressure forecasting, spike detection, and zero-shot spoken retrieval rather than live physical hardware actuation.
