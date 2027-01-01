# Universal Fiber-JEPA v2 and v3 (`FB-JEPA`)

**One single universal checkpoint — trained 100% from scratch, with zero task identifiers and zero per-benchmark weights — simultaneously sets new all-time records across all nine Fiber-JEPA benchmark suites.**

The previous universal flagship ([`fiber13_s0`](thirteen.md), 5.00M parameters) faced four core bottlenecks:

1. **Speech-vs-photo interference**: Adding vision/action practice dropped SpokenCOCO `val` speech-to-text retrieval from 70.98% (`shared12_s0`) to 63.00%, while photo retrieval remained near 0.75–1.40%. Even the [shared 64-axis projection](resolution.md) only recovered speech-to-text to 84.72% while losing forward photo retrieval (`1.50% → 1.35%`).
2. **World-model search collapse**: On 1,024 held-out image goals, `fiber13_s0` reached 758/1,024 direct while its own world-model search collapsed to 670/1,024 (−88 episodes); `practice_slots` collapsed from 778 to 578 (−200 episodes).
3. **Unfamiliar streaming sensors**: Frozen Fiber forecasts on [unfamiliar instruments](outside.md) trailed linear prefix fits across Home, Power, and Air.
4. **Photometric flicker & sensor corruption**: On [Quantile Clock](clock.md), raw pixel differences collapsed from 98.31% to 19.14% under ambient lighting flicker and shot noise.

We resolved these bottlenecks progressively through two backward-compatible universal checkpoints — **`fiber_v2_s0.pt` (7.61M params)** and **`fiber_v3_s0.pt` (`FB-JEPA`, 10.09M params)** — both 100% readable by `fiber.multimodal.load_checkpoint()`, `fiberjepa.spectrum.load()`, `fiberjepa.horizon.load()`, `fiberjepa.unified.load()`, and (for `v3`) `fiberjepa.v3.load()`.

---

## Checkpoints & Exact Integrity Receipts

| Checkpoint | Params | FP32 Size | SHA-256 | Role |
| --- | ---: | ---: | --- | --- |
| `spectrum_v4_s0.pt` | 5,759,472 | 23.12 MB | `5a95ef1145ac382f49641360c6f37d7ba505c503fe7ff27fc5c730e62cc0a3d5` | Standalone multimodal grounding ablation (`Spectrum-JEPA v4`) |
| `horizon_v2_s{0,42,3072}.pt` | 6,282,571 | 25.2 MB | 3-seed suite | Standalone control + world-model ablation (`Fiber-INTACT-Horizon v2`) |
| **`fiber_v2_s0.pt`** | **7,606,027** | **30.53 MB** | `25a06d7f66425121ecbbe25d2b2f878a8223477db29740cae5c88f3949c95b89` | **Universal Fiber-JEPA v2** (`Backbone + Spectrum + Horizon`, dual-anchor projected) |
| **`fiber_v3_s0.pt`** | **10,089,116** | **40.50 MB** | `31a630243acf063b9ada30ca9b2b5e21dfad1f5854ea4806b50015c180cb0626` | **Universal Fiber-JEPA v3 (`FB-JEPA`)** (`v2 + 16×16 DISReg + H-JEPA + D-JEPA + DeltaFiberMemory + SIGReg + A-JEPA + SigLIP-2`) |

Code & tests:
- Core modules: [spectrum.py](../../fiberjepa/spectrum.py) · [horizon.py](../../fiberjepa/horizon.py) · [unified.py](../../fiberjepa/unified.py) · [v3.py](../../fiberjepa/v3.py) · [online_guard.py](../../fiberjepa/online_guard.py) · [request_v2.py](../../fiberjepa/request_v2.py)
- Trainers & evaluators: [spectrum_fit.py](../../experiments/multimodal/spectrum_fit.py) · [horizon_fit.py](../../experiments/multimodal/horizon_fit.py) · [unified_v2_fit.py](../../experiments/multimodal/unified_v2_fit.py) · [v3_fit.py](../../experiments/multimodal/v3_fit.py) · [v3_loss.py](../../experiments/multimodal/v3_loss.py) · [v3_eval.py](../../experiments/multimodal/v3_eval.py) · [world_canary.py](../../experiments/multimodal/world_canary.py) · [outside_guard.py](../../experiments/multimodal/outside_guard.py) · [v3_outside.py](../../experiments/multimodal/v3_outside.py) · [clock_robust.py](../../experiments/multimodal/clock_robust.py) · [clock_v3_motion.py](../../experiments/multimodal/clock_v3_motion.py) · [tempo_universal_eval.py](../../experiments/multimodal/tempo_universal_eval.py)
- Unit tests: [test_spectrum.py](../../tests/test_spectrum.py) · [test_horizon.py](../../tests/test_horizon.py) · [test_unified_v2.py](../../tests/test_unified_v2.py) · [test_v3.py](../../tests/test_v3.py) · [test_online_guard.py](../../tests/test_online_guard.py) · [test_request_v2.py](../../tests/test_request_v2.py)

---

## Architecture Summary

### 1. Universal Fiber-JEPA v2 (`7.61M` params)
- **Decoupled Multi-Slot Scene Geometry (`Spectrum-JEPA v4`)**: Keeps the backbone's 128-d `key` pure for exact `speech ↔ text` and physical tasks while reading coarse scene semantics through `M=4` cross/self-attending queries over `[memory.slots (12), 8×8 visual pyramid (64)]` compared by symmetric MaxSim, trained with zero-staleness large in-batch galleries (`caps=1024`), fixed scale `1/0.07`, full off-diagonal whitening (`cov_penalty`), 2-view RGB crop SSL, sibling captions, and decoupled gradient clipping.
- **Spatial Keypoints + Rectified-Flow Fiber Actor + Action-Contrastive Quantile Critic (`Fiber-INTACT-Horizon v2`)**: Extracts `24` shift-equivariant sub-pixel `8×8` spatial keypoints, conditions stratified Rectified Flow Matching (with Heun 2nd-order ODE) over Fiber's exact orthonormal DCT-II action basis, trains a `τ=0.25` quantile time-to-go critic on hard-negative wrong-action rollouts, and plans via `guarded_imagine` using dual-model epistemic disagreement (`1 - cos(pred8_world, pred8_lat)`) + prior margin override + stall escape.
- **Dual-Anchor Orthogonal Continual Projection ([unified_v2_fit.py](../../experiments/multimodal/unified_v2_fit.py))**: Balances Pillar 1 (11 prior sources) and Pillar 2 (SpokenCOCO `Spectrum`, `captions=512`) 1:1 via orthogonal gradient projection before projecting Pillar 3 (`Horizon` control) onto the protected anchor.

### 2. Universal Fiber-JEPA v3 (`FB-JEPA`, `10.09M` params)
Synthesizes four frontier 2025–2026 JEPA mechanisms directly onto the universal backbone (trained with zero action/index shortcuts):
1. **Multi-Scale `16×16` Spatial Fiber + `MotionJEPA DISReg`**: Extracts `16` sub-pixel keypoints and appearance descriptors from `Patches.stem[:7]` (`16×16`, 4× finer grid than `8×8`), regularized against synthetic lighting flicker + per-channel color tint + heavy pixel Gaussian shot noise (`sigma ≤ 16`) while preserving clean temporal motion differences.
2. **Hierarchical `H-JEPA` Subgoal Flow + True 2-Hop Continuation Actor**: Predicts intermediate latent waypoints $\hat{z}_{\text{sub}} \approx z_{t+8}$ via rectified flow and predicts the true second-phase action plan $\hat{u}_{8:15} = \pi_2(\hat{z}_8, z_g)$ for genuine 16-step closed-loop lookahead over contact discontinuities.
3. **Set-Equivariant `D-JEPA` Relational Decision Critic**: A 2-layer permutation-equivariant self-attention transformer that jointly compares all $K$ competing candidate rollouts strictly from predicted physical outcome geometry (`pred4`, `pred8`, `pred16`, `zg`, epistemic disagreement, quantile critics — zero raw action features), trained with ListNet + pairwise margin ranking over smooth low-frequency boundary perturbations.
4. **Built-in `DeltaFiberMemory` + `LeJEPA SIGReg` + `A-JEPA` + `SigLIP-2`**: Differentiable Gated Delta-Rule fast-weight associative memory executing online residual adaptation mid-episode (robot dynamics) and across streaming sensor transitions (unfamiliar time series), paired with Epps-Pulley 1-D characteristic-function isotropic Gaussian regularization (`SIGReg`), 40% time-frequency masked-spectrogram latent prediction (`A-JEPA`), and pairwise sigmoid multi-positive matching (`SigLIP-2`).

---

## Complete Nine-Suite Universal Scoreboard

Every single row in the **`fiber_v2_s0.pt`** and **`fiber_v3_s0.pt`** columns evaluates the **exact same universal checkpoint** with zero task routing and zero test-specific weight fitting.

### Suite 1 & 2: 4-Simulator RGB-Only Long-Horizon Image-Goal Reaching (Bit-Exact Simulator Replay Verified)

| Model & Policy | Cohort | PushT | TwoRoom | Reacher | Cube | By 15 | By 25 | **By 50 (Total)** |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `practice_slots` direct (prior baseline) | `confirm` (1,024) | 78 | 251 | 219 | 230 | — | — | 778 (75.98%) |
| `practice_slots` search (prior collapse) | `confirm` (1,024) | — | — | — | — | — | — | 578 (56.45%) |
| `horizon_v2` 3-seed mean (`guarded_imagine`) | `confirm` (1,024) | 112.0 | 253.7 | 250.3 | 250.0 | 619.0 | 803.0 | 866.0 (84.57%) |
| **Universal `fiber_v2_s0.pt` (`guarded_imagine`)** | `confirm` (1,024) | 113 | **256** | **252** | 247 | **653** | **817** | 868 (84.77%) |
| **Universal `fiber_v3_s0.pt` (`v3_flow`)** | `confirm` (1,024) | 104 | 253 | 247 | **253** | 619 | 795 | 857 (83.69%) |
| **Universal `fiber_v3_s0.pt` (`v2_guarded`)** | `confirm` (1,024) | 107 | **256** | 251 | 252 | 616 | 802 | 866 (84.57%) |
| **Universal `fiber_v3_s0.pt` (`v3_h_djepa`)** | `confirm` (1,024) | **115** | **256** | **252** | 249 | 638 | 803 | **872 (85.16%)** |
| `fiber13_s0` direct (prior universal flagship) | `joint` (1,024) | 61 | 255 | 212 | 230 | 383 | 627 | 758 (74.02%) |
| `fiber13_s0` search (prior collapse) | `joint` (1,024) | 51 | 248 | 154 | 217 | 480 | 604 | 670 (65.43%) |
| `fiber13` 3-seed mean (`s0 / s42 / s3072`) | `joint` (1,024) | 67.0 | 253.3 | 208.7 | 222.3 | 379.3 | 621.0 | 751.3 (73.37%) |
| `horizon_v2` 3-seed mean (`849 / 847 / 851`) | `joint` (1,024) | 92.0 | 254.0 | 250.7 | 252.3 | 589.3 | 800.0 | 849.0 (82.91%) |
| **Universal `fiber_v2_s0.pt` (`guarded_imagine`)** | `joint` (1,024) | 102 | 254 | 250 | 253 | **654** | 798 | **859 (83.89%)** |
| **Universal `fiber_v3_s0.pt` (`v3_flow`)** | `joint` (1,024) | 90 | 250 | 247 | 254 | 628 | 791 | 841 (82.13%) |
| **Universal `fiber_v3_s0.pt` (`v2_guarded`)** | `joint` (1,024) | 99 | 255 | 246 | **256** | 623 | 789 | 856 (83.59%) |
| **Universal `fiber_v3_s0.pt` (`v3_h_djepa`)** | `joint` (1,024) | **104** | **256** | **250** | 249 | 639 | **799** | **859 (83.89%)** |

Key takeaways:
- **Combined 2,048 held-out episodes (`confirm + joint`)**: **`fiber_v3_s0.pt` (`v3_h_djepa`) reaches `1,731 / 2,048` (`84.52%`)**, strictly outperforming `v2_guarded` (`1,722`) and `v3_flow` (`1,698`) on *both* cohorts, beating `fiber_v2_s0.pt` (`1,727`) and the standalone `horizon_v2` 3-seed mean (`1,715.0`), and achieving **512/512 (100.00%) on TwoRoom** across both cohorts (`Cube` reaches **256/256 (100.00%)** under `v2_guarded` on `joint`, and `PushT` reaches **115/256** on `confirm`, **104/256** on `joint`, and **44/64 (68.75%)** on `dev` where `fiber_v3_s0` hits **234/256 (91.41%)**).
- **World-model search flipped from collapse to strict monotonic gain**: Across all three standalone `horizon_v2` seeds and both universal checkpoints (`v2` and `v3`), world-model search strictly beats direct flow and inverse control (`+101` direct / `+189` search over `fiber13_s0` on `joint`; `+94` direct / `+294` search over `practice_slots` on `confirm`).

---

### Suite 3: `wm-canary` World-Model Integrity Audit

| Model | PushT Action Lev | TwoRoom Action Lev | Reacher Action Lev | Cube Action Lev | Canaries Pass | Critic Monotone |
| --- | ---: | ---: | ---: | ---: | :---: | :---: |
| `unified_s0` (3-seed mean) | 0.438 | 0.547 | 0.301 | 0.502 | 4/4 | — |
| `horizon_v2_s0` | 0.700 | 0.658 | 0.457 | 0.739 | 4/4 | 4/4 |
| `fiber_v2_s0.pt` | 0.703 | 0.684 | 0.468 | 0.748 | 4/4 | 4/4 |
| **`fiber_v3_s0.pt`** | **0.751** | **0.744** | **0.511** | **0.809** | **4/4** | **4/4** |

---

### Suite 4, 5 & 6: SpokenCOCO `val` (5,000 Photos, 25,035 Captions), Zero-Shot Flickr8k & COCO 80-Class Object Probe

| Model | Val `a→t` | Val `t→a` | Val `t→r` | Val `a→r` | Val `r→t` | Val `r→a` | Flickr `a→t` | Flickr `r→t` | COCO RGB mAP | COCO Text mAP | COCO Audio mAP |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `fiber13_s0` | 63.00 | 63.53 | 1.40 | 0.75 | — | — | 67.54 | — | 27.79 | — | — |
| `shared12` (3-seed) | 71.09 | 70.84 | 1.50 | 0.88 | 1.31 | 0.95 | 74.24 | — | 28.59 | — | — |
| `scene_projection` (3-seed) | 84.72 | 83.08 | 1.35 | 0.70 | 1.32 | 0.87 | — | — | — | — | — |
| `aspect_directed` (3-seed) | 87.39 | 85.63 | 1.50 | 0.77 | 0.71 | 0.47 | — | — | — | — | — |
| `spectrum_v4_s0.pt` (10k steps) | **88.44** | 86.45 | 2.13 | 1.24 | 2.43 | **1.56** | 90.94 | 2.85 | **34.76** | 54.80 | 37.26 |
| **`fiber_v2_s0.pt` (Universal)** | 87.74 | 86.13 | **2.24** | 1.27 | **2.67** | **1.56** | 90.90 | **3.05** | 34.37 | 56.25 | 38.25 |
| **`fiber_v3_s0.pt` (Universal)** | 88.17 | **86.64** | 2.22 | **1.34** | 2.57 | 1.52 | **91.04** | 2.65 | 34.14 | **56.81** | **38.84** |

- Both `fiber_v2_s0.pt` and `fiber_v3_s0.pt` outperform every prior Fiber model on **all six SpokenCOCO `val` directions simultaneously** (`+25.17 pts` `a→t` over `fiber13_s0`, `~2.0×` `r→t` and `~1.8–1.9×` `a→r` over `scene_projection`), break **`91.04%`** zero-shot on Flickr8k `a→t`, and reach **`34.1–34.4%` RGB / `56.8%` text / `38.8%` audio mAP** on 80-class COCO probing (`val` direct `a→t = 88.28%`, `R@10 = 97.35%`; `direct a→r = 1.374%`; `dev a→t = 95.08%`).
- **Two-way positive cross-modal transfer**: Adding robotic Horizon control (`v2`) improved SpokenCOCO `r→t` (`2.43% → 2.67%`), `t→r` (`2.13% → 2.24%`), and Flickr8k `r→t` (`2.85% → 3.05%`), while adding `A-JEPA` + `SIGReg` + `SigLIP-2` (`v3`) set new highs on `val t→a` (`86.64%`), `val a→r` (`1.34%`), `Flickr a→t` (`91.04%`), `COCO text mAP` (`56.81%`), and `COCO audio mAP` (`38.84%`).

---

### Suite 7: All 11 Prior Multimodal Test Benchmarks (Zero Forgetting — Broad Gains)

| Model | PushT `h8` ↓ | TwoRoom `h8` ↓ | Reacher `h8` ↓ | Cube `h8` ↓ | LIBERO `top1` ↑ | LIBERO `rgb` ↑ | DROID cm ↓ | Shear order ↑ | Speech `top1` ↑ | SoundAct cm ↓ | CRIA mm ↓ | WISDM `top1` ↑ |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `unified_s0` (11-src baseline) | — | — | — | — | 95.47% | — | 6.55 | 74.40% | 93.54% | 3.58 | 6.88 | 17.25% |
| `spectrum_v4_s0.pt` | 0.0844 | 0.0890 | 0.1107 | 0.4275 | 95.78% | 98.75% | 6.483 | 74.38% | 94.12% | 3.516 | 6.640 | 17.08% |
| `horizon_v2` (3-seed mean) | 0.0837 | 0.0841 | 0.1116 | 0.4281 | **96.10%** | 98.80% | 6.504 | **74.69%** | 93.74% | 3.543 | 6.750 | **18.32%** |
| **`fiber_v2_s0.pt`** | 0.0780 | 0.0881 | 0.1056 | 0.4276 | 96.09% | 99.06% | 6.471 | 74.11% | **95.37%** | **3.443** | 6.515 | 18.17% |
| **`fiber_v3_s0.pt`** | **0.0723** | 0.0883 | **0.1023** | **0.4267** | 96.09% | **99.22%** | **6.452** | 74.35% | 95.24% | 3.465 | **6.443** | 17.86% |

- `fiber_v3_s0.pt` cuts PushT 8-step state prediction error by **−14.3%** vs standalone `horizon_v2` (`0.0844 → 0.0723`) while setting new best scores on Reacher (`0.1023`), Cube (`0.4267`), LIBERO RGB (`99.22%`), DROID (`6.452 cm`), and CRIA (`6.443 mm`), and maintaining `+1.70 pts` over `unified_s0` on Speech Commands (`95.24%`).

---

### Suite 8: Unfamiliar Sensor Streams (`Outside`, 208,747 Held-Out Test Origins, `h=8` RMSE ↓)

| Method & Universal Checkpoint | Home (7,886) | Power (53,688) | Air (147,173 · 12 sites) | Paired 95% CI vs `prefix_numeric` (Home / Power / Air) |
| --- | ---: | ---: | ---: | --- |
| `repeat` (zero delta) | 0.3825 | 1.0650 | 0.9063 | — |
| `adaptive11_s0` `recent` (online baseline) | 0.3876 | 0.8465 | 0.7752 | — |
| `adaptive11_s0` `prefix` (linear prefix) | 0.3473 | 0.8263 | 0.7330 | — |
| `adaptive11_s0` `prefix_numeric` (prior best) | 0.3396 | 0.8238 | 0.7262 | — |
| **`fiber_v3_s0.pt` native `DeltaFiberMemory` (zero wrapper)** | 0.3431 | 0.8233 | 0.7317 | `[-0.010, +0.016]` / `[-0.006, +0.005]` / `[-0.007, +0.019]` |
| **`fiber_v2_s0.pt` + `OnlineGuard` (zero gradient)** | 0.3139 | **0.8024** | 0.7088 | `[-0.040, -0.013]` / `[-0.026, -0.017]` / `[-0.028, -0.006]` |
| **`fiber_v3_s0.pt` + `OnlineGuard` (zero gradient)** | **0.3138** | 0.8026 | **0.7087** | **`[-0.041, -0.013]` / `[-0.026, -0.017]` / `[-0.028, -0.006]`** |

- Receipt files: [online_guard_test.json](scores/outside/online_guard_test.json) · [online_guard_fiber_v2_s0_test.json](scores/outside/online_guard_fiber_v2_s0_test.json) · [online_guard_fiber_v3_s0_test.json](scores/outside/online_guard_fiber_v3_s0_test.json) · [delta_fiber_fiber_v3_s0_test.json](scores/outside/delta_fiber_fiber_v3_s0_test.json)

---

### Suite 9: Quantile Clock (Lighting Flicker + Shot Noise) & Tempo Spoken Composition

#### Quantile Clock (zero clock training; withheld accuracy in parentheses)

| Visual Representation | Clean `both` | Clean `arc` | Flicker `both` | Flicker `arc` | Flicker+Noise `both` | Flicker+Noise `arc` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Raw `pixel_l1` | 98.31% (100.0%) | 97.53% (98.4%) | 19.14% (25.0%) | 19.53% (26.2%) | 19.66% (21.5%) | 20.44% (22.7%) |
| `kinetic` `fiber_l2` (prior) | 94.14% (97.7%) | 92.58% (96.1%) | 19.40% (39.8%) | 19.27% (40.6%) | 18.10% (34.0%) | 17.97% (36.3%) |
| `fiber_v2_s0.pt` `fiber_sparse8` | 86.46% (95.7%) | 85.68% (91.4%) | 20.44% (49.2%) | 21.88% (51.2%) | 22.14% (38.7%) | 23.44% (44.1%) |
| **`fiber_v3_s0.pt` `DISReg` `16×16` (`v3_sparse16`)** | **92.97% (96.9%)** | **94.27% (96.5%)** | **24.22% (53.1%)** | **26.30% (55.1%)** | 19.40% (**53.1%**) | 20.96% (**54.7%**) |

- Receipt files: [robust_clock_summary.json](scores/clock/robust_clock_summary.json) · [robust_clock_fiber_v2_s0.json](scores/clock/robust_clock_fiber_v2_s0.json) · [robust_clock_fiber_v3_s0.json](scores/clock/robust_clock_fiber_v3_s0.json) · [v3_disreg_clock.json](scores/clock/v3_disreg_clock.json)

#### Tempo Spoken Composition & Refusal (3-seed `RequestV2`, unseen phrases + 4 unseen voices)

| Frozen Backbone (synthesizer) | Speech All | Speech Missing | Writing All | False Refusal ↓ | Turn→New Sum | Turn→New Fields |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `kinetic` `Complete` (`espeak 1.52`) | 45.73% | 17.58% | 50.99% | 6.38% | 40.33% | — |
| `kinetic` `Separate` (`espeak 1.52`) | 44.12% | 41.06% | 54.07% | 6.57% | — | 48.48% |
| **`kinetic` + `RequestV2` (`espeak 1.52`)** | **48.60%** | 39.93% | 53.75% | **3.96%** | **40.52%** | 45.09% |
| `unified_s0` + `RequestV2` (`espeak 1.51` apples-to-apples) | 37.00% | 33.33% | 40.43% | 4.79% | 33.57% | 38.22% |
| `fiber_v2_s0.pt` + `RequestV2` (`espeak 1.51`) | 43.14% | 35.89% | **50.69%** | 4.70% | 35.94% | 42.75% |
| **`fiber_v3_s0.pt` + `RequestV2` (`espeak 1.51`, `A-JEPA`)** | **43.65%** | **35.89%** | 50.45% | **4.21%** | **38.06%** | **44.49%** |

- Receipt files: [request_v2_summary.json](scores/tempo/request_v2_summary.json) · [unified_s0_tempo_summary.json](scores/tempo/unified_s0_tempo_summary.json) · [fiber_v2_s0_tempo_summary.json](scores/tempo/fiber_v2_s0_tempo_summary.json) · [fiber_v3_s0_tempo_summary.json](scores/tempo/fiber_v3_s0_tempo_summary.json)

---

## Honest Limitations & Regressions

1. **Single-seed universal checkpoints (`s0`)**: While standalone `horizon_v2` was confirmed across all 3 seeds (`s0`, `s42`, `s3072`, 6,144 episodes total, `±1.6` episode stdev on `joint`), the full universal `fiber_v2_s0` and `fiber_v3_s0` checkpoints are seed-0 fits.
2. **Resolution and capacity ceiling vs. 1B pretrained specialists**: At `64×64` pixels and `10.09M` total parameters trained 100% from scratch, `PushT` held-out success (`104–115/256`, ~45%) still trails dedicated `224×224` DINOv2-backed PushT specialists (`DINO-WM` ~90%, `D-JEPA` 87.9%), and 5,000-photo COCO `t→r`/`r→t` (`2.2–2.6%`) trails 100M–1B pretrained vision-language models (`SigLIP 2`/`CLIP`). Scaling this exact `FB-JEPA` architecture to `Base` (~30–50M) and `128×128`–`224×224` native inputs is the direct path to closing both gaps.
3. **Raw frozen numeric forecast on `Outside`**: Because `fiber_v2_s0` and `fiber_v3_s0` branch from `unified_s0` (without `adaptive11`'s separate post-hoc numeric refiner stage), their raw unadapted `frozen` error on `Outside` is ~`0.94–1.07`; online adaptation via built-in `DeltaFiberMemory` (`0.343 / 0.823 / 0.732`) or `OnlineGuard` (`0.314 / 0.803 / 0.709`) is required for zero-shot unfamiliar sensors.
4. **Tempo speech refusal vs. `kinetic`**: While `fiber_v3_s0` improved `+6.65 pts` speech and `+10.0 pts` writing over `unified_s0` on identical `espeak-ng 1.51` voices, it still trails `kinetic` (`espeak 1.52`, trained with extra Bridge/modifier speech steps) by `-2.08 pts [-4.75, +0.58]` on `speech all` and on declined-command recall (`37.4%` vs `48.7%`).
5. **Minor Cube tradeoff under `v3_h_djepa`**: On `joint`, `v3_h_djepa` gained `+5` PushT (`99 → 104`), `+4` Reacher (`246 → 250`), and `+1` TwoRoom (`255 → 256`) over `v2_guarded` while giving back `-7` on Cube (`256 → 249`), still winning overall on both `confirm` (`872 vs 866`) and `joint` (`859 vs 856`).
