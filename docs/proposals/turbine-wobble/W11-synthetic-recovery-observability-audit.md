# W11 (T59) — Staged synthetic recovery and independent real-data observability

**Status:** S1 fixture v4 ACCEPTED (2026-11-10); S1a+S1b complete (2026-11-14) — direction recovered (cos-sim ~0.97) but amplitude only 2–5% of GT in BOTH runs; timestamps exonerated as the binding constraint; next: initialization/loss/regularization/parameterization investigation; O1 remains a partial three-camera audit; W12 blocked
**Phase:** 15 (Evidence-Gated Recovery and Redesign)  
**Depends on:** W8 (T56) and W10 (T58)  
**Experiments:** S1–S8 (one-factor synthetic recovery) and O1 (existing-footage observation audit)  
**Gate before W12:** Perfect-case recoverability is established, realistic synthetic failure factors are isolated, and independent real target-band evidence is classified as repeatable, absent, contaminated, or inconclusive.

---

## 1. Objective

Separate four questions that the existing real-scene runs cannot answer independently:

1. Can the optimization recover a known signal under perfect observations?
2. Which realistic defect causes recovery to fail?
3. Does the original footage contain repeatable target-band spatial evidence independently of 4DGS?
4. Is a real-data failure caused by the model, the observation process, or inadequate reference evidence?

The synthetic and existing-footage tracks may proceed in parallel after S0, but neither may be used to excuse a failure in the other.

## 2. Shared synthetic scene contract

Use a scene and renderer configuration close enough to the real project to exercise production code, while retaining exact ground truth for geometry, motion, identity, timing, and visibility.

Initial conditions:

- real ten-camera layout and physical per-camera timestamps;
- static background and one textured rigid housing;
- fundamental-only translation at 5.690745 Hz;
- projected amplitudes spanning approximately 0.1–0.7 px;
- nominal 10 ms mid-exposure observation model;
- stable Gaussian IDs and ground-truth motion memberships;
- one motion component plus null before any multi-component test.

Ground truth must include component trajectories, responsibilities, null/outlier labels, camera offsets, and parent/child operations when those factors are tested. Keep optimization budgets, random seeds, supervision, and evaluation populations paired where possible.

## 3. One-factor synthetic ladder

| Experiment | Added or controlled factor | Primary readouts | Decision enabled |
|---|---|---|---|
| S1 | Perfect poses/times, one rigid mode, no noise | Amplitude/phase recovery, responsibility, static leakage | Basic optimization and model adequacy |
| S2 | Sub-pixel noise, static warm-up, realistic appearance, densification schedule | Bias/variance, canonical artifacts, branch attribution | Initialization and gradient-competition effects |
| S3 | 200/400/800 temporal bins with paired supervision | Recovery versus capacity and regularization | Evidence-based grid selection |
| S4 | Native HexPlane, low-rank, sparse-control, or no residual | Component theft, off-band residual, trajectory noise, PSNR | Residual role and capacity |
| S5 | Known camera offsets, drift, and rolling-shutter row time | Offset/motion degeneracy and phase recovery | Whether learnable timing is identifiable |
| S6 | Two rigid groups, non-rigid transient, background person | Model order, null recall, false static motion | Segmentation and component-count policy |
| S7 | Known split/merge and child truth | Parent/child labels, matched-identity statistics | Provenance and inheritance correctness |
| S8 | GOP-like modulation, blocking, exposure/common-mode changes | False modes, background phasors, robustness | When real-video artifacts dominate |

Do not begin with every defect enabled. A realistic all-factor failure cannot identify the binding constraint.

### Required synthetic metrics

- complex amplitude/phase and waveform error;
- weighted SE(3) residual normalized by trajectory noise;
- ARI/NMI and boundary F-score where labels exist;
- null/outlier recall and responsibility calibration;
- component-versus-residual target-band energy;
- static-region phasors relative to noise;
- parent/child consistency;
- stability across seeds, time windows, and Gaussian subsets;
- PSNR/SSIM as secondary guardrails.

Higher harmonics remain disabled in the initial suite because the second and third fundamentals exceed per-camera Nyquist.

## 4. O1 existing-footage observation audit

### 4.1 Independent optical tracks

- Track multiple small patches on rigid moving housing/shaft geometry in every usable camera.
- Avoid static casing corners, rotating blade interiors, and large decorrelating patches.
- Retain W2 quality thresholds unless replacements are preregistered.
- Report per-camera real/render complex phasors, amplitude ratio, absolute phase residual, vector error, real $R^2$, visibility, and rejection reasons.
- Repeat over temporal windows and leave-one-camera-out subsets.

The current three-view evidence is partial and view-dependent; it is not a strict rig-wide pass. Other cameras rejected for low amplitude or low $R^2$ remain rejected or inconclusive, not negative evidence of no physical motion.

### 4.2 Full-field target-band modes

Compute per-camera complex phasor images using actual physical timestamps. Derive candidate spatial modes with spatial PCA, blind source separation, or operational modal analysis. Project reconstructed Gaussians into these support maps using renderer visibility weights.

Treat 2D modes as independent spatial evidence, not metric amplitude truth or a reason to lower optical quality gates.

### 4.3 Contamination controls

- Estimate camera/egomotion common mode from several textured static patches.
- Report raw and common-mode-corrected tracks separately.
- Compare target-band maps with GOP cadence, keyframes, block boundaries, quantization, and previous transcodes.
- Inspect exposure, gain, white balance, sharpening, and background intensity modulation.
- Fit phase versus image row on several rigid patches with spatial-mode controls before proposing rolling-shutter rendering.
- Preserve original compressed streams and sidecar/packet timestamps.

If raw target-band modes are not repeatable across time windows and static controls contain comparable energy, classify real observability as failed or inconclusive rather than increasing deformation capacity.

## 5. Decision logic

1. **S1 fails:** investigate initialization, loss balance, regularization, or motion parameterization.
2. **S1 passes and a later synthetic stage fails:** address the specific factor introduced at that stage.
3. **Synthetic passes but real data fails:** prioritize timing, camera motion, compression, calibration, and observability.
4. **Real 2D modes are strong but 4D recovery fails:** use the modes to guide constrained multi-view triangulation or component fitting.
5. **Synthetic passes and real 2D evidence is weak:** prioritize recapture and independent sensing over more 4DGS training.
6. **Reference tracks are inadequate:** return `INCONCLUSIVE`; do not treat them as clean falsification or as a pass.

## 6. Deliverables, acceptance gate, and stop conditions

**Deliverables:**

- reproducible S1–S8 synthetic suite with ground truth and paired configs;
- per-stage recovery and failure-attribution report;
- O1 multi-patch optical and full-field modal audit;
- static, compression, photometric, and row-phase control report;
- explicit model-versus-observation decision for W12 and any recapture planning.

### Synthetic-scene acceptance gate

Scene work remains scene-only until acceptance: do not modify or run training, evaluation, O1, or unrelated infrastructure. Produce a smoke capture and present all of the following for review:

- an all-camera contact sheet at representative first/middle/last motion phases;
- close crops of the moving asset in every camera;
- side-by-side comparisons with representative real footage;
- a motion-exaggerated preview showing that only the intended object moves;
- a separately labeled technical-QA report covering geometry, timing, visibility, actual rendered-asset coverage, and motion amplitude.

Technical QA is not visual acceptance. Nonblank frames, temporal variation, projected bounding-box area, and configured-frequency agreement are sanity checks only; they cannot approve composition, recognizability, lighting, framing, or experimental usability. Every new scene version begins in this state:

```text
visual_acceptance: PENDING_USER
full_capture: BLOCKED
conversion_training_evaluation: BLOCKED
```

Only the user's explicit `ACCEPT <scene-version>` changes that state. An agent must not approve its own scene, interpret a previous technical-QA artifact as approval, or continue to full capture, conversion, training, evaluation, W12, or another scene version while acceptance is pending or rejected.

After a failed smoke, make at most one targeted correction; stop and report after a second failed smoke. Do not relax thresholds to obtain a pass or use a full capture for debugging. A user question or criticism pauses execution pending explicit direction.

**Other stop conditions:** an S0 failure invalidates the suite; changing several factors without paired controls invalidates attribution; low-quality reference tracks cannot support a physical pass; unstable real target-band evidence blocks claims that a higher-capacity model solved recovery.

---

## 7. Implementation status (2026-11-07)

### Post-mortem: prior S1 is INVALID — fixture QA failed

The first S1 harness (`scripts/w11_synth_scene.py`, commits `eb7f959`–`63c2db1`) used a bespoke homography rasterizer. The session spent approximately 3 h 35 min across 31 generation attempts, repeatedly rewriting projection/placement/near-plane logic. Several commands masked generator failures through pipelines ending in `tail` without `pipefail`, and full 2,610-frame jobs were started before a one-frame-per-camera visual gate.

The final saved fixture does not meet the §2 contract: cam01 contains fractured checkerboard geometry, and cam02/cam09/cam10 are predominantly blank with only 0.616%, 0.329%, and 0.076% non-white coverage respectively. The 800-pixel visibility threshold and center-in-frame check were insufficient. The claimed projected amplitudes were upper bounds (`A*f/depth`), not projected GT endpoints; the S1 images omitted the nominal 10 ms exposure; wall point colors were sampled at unrelated UVs; and S1 training densified/pruned a population that was supposed to retain stable IDs and exact membership.

Consequently the 6k/15k amplitude, phase, ARI, static-leakage, and budget results are retained only as diagnostics on an invalid fixture. They cannot establish that perfect-case recovery fails, and the “65% off-surface floaters” claim is not a controlled densification finding. W12 remains blocked pending a valid S1.

### Replacement S1 attempt — v2 visually REJECTED and removed

- `assets/w11_s1_v2/MovingHousing.glb` and `asset_manifest.json` retain the user-supplied Kimi 3D Make source asset and its provenance. Asset validity does not imply scene acceptance.
- The rejected v2 harness used Isaac Sim/USD, real camera poses/timing, and automated technical checks, but its composition and use of the asset failed user visual inspection. Nonblank frames, temporal variation, projected endpoints, and bounding-box area did not establish usability.
- The v1/v2 scene harnesses, generated captures, training outputs, presets, tests, and derived USD inputs were removed during cleanup. They must not be restored or cited as a valid fixture. Any replacement scene is a new version beginning at `PENDING_USER` under §6.
- S1 remains at 6,000 iterations with fixed offsets and one W4 Fourier component. Densification remains an S2 factor. A future accepted run must produce separate, run-versioned evaluation artifacts and canonical manifests; a 15k run must never overwrite the 6k report.

### O1 existing-footage audit — incomplete

The exploratory O1 v1/v2 scripts and generated maps produced during the failed S1 sessions were removed during cleanup. They were partial three-camera image-domain analyses, not completed physical-observability evidence. O1 must be reimplemented and rerun through the accepted workflow before making any observability, W12, or W14 decision.

### S1 fixture v4 — ACCEPTED (2026-11-10), capture + S1a training complete (2026-11-13)

- Fixture: `assets/w11_s1_v4/TurbineRoom.usdz` (user-supplied), repaired for Isaac Sim 6.0.1 RTX (`--prepare`: GeomSubsets split into 5 directly-bound housing meshes — the subset representation crashes `rtx.hydra`; all Blender lights removed — scene lights + any added prim render black). Harness: `scripts/w11_s1_v4_capture.py`.
- Contract conformance: real 10-camera poses/intrinsics/timestamps from `data/multipleview/lego_turbine_base`; 164 frames @ 20.00393 fps; fundamental-only housing translation at f0 = 5.690745121784875 Hz; projected per-camera amplitudes 0.100–0.700 px (0.477 mm 3D); 10 ms mid-exposure via K=5 sub-sample averaging; per-frame labeled instance segmentation (GT membership = 5 `mesh_*` prims); full capture 10 cams × 164 frames QA-passed; user accepted (`acceptance.json`).
- Conversion: `runs/w11_s1_v4-2da9330d/convert_out/data/multipleview/w11_s1_v4` (target_radius 4.0, total_scale 8.294; preset `orchestrator/pipeline/config/presets/w11_s1_v4.yaml`). 150k-point init cloud with GT labels.
- S1a (stock pipeline, SHARED frame times — per-camera offsets ignored): run `w11_s1_v4-dcf385f0`, train PSNR 40.97 / test 38.58 @ 14k. Recovery analysis (`scratch/w11_s1_recovery_analysis.py`): housing population phasor recovers the GT direction (cos-sim 0.98) but only 5.2% of GT amplitude, phase +22 deg off; static leakage 31% of the (small) housing signal; per-point f0 SNR ~0.2 (no per-point recovery). Trajectory-space recovery of a 0.1–0.7 px signal FAILS under the stock observation model — consistent with the per-camera timestamp conflict (±20 ms offsets = ±41 deg phase at f0) forcing the deformation toward the temporal mean (zero motion).
- S1b (one-factor change: real per-camera timestamps via `offsets.json` in the scene dir, loader `use_camera_offsets`): run `w11_s1_v4-30050ee9` (an earlier attempt `w11_s1_v4-f2ebb77c` was user-paused with no checkpoint and superseded). Train PSNR 43.0 (up from 40.97 — timestamp correction improves image fit), but trajectory-space recovery does NOT improve: housing population phasor 2.1% of GT amplitude (vs 5.2% S1a), direction cos-sim 0.97, phase −12.5 deg, static leakage 21%. **Verdict: the ±41 deg timestamp conflict is NOT the binding constraint.** Both runs recover the motion direction but ~20–50× too little amplitude — consistent with the 0.1–0.7 px signal being below the effective gradient/regularization floor of the stock deformation pipeline. Per §5 decision logic: S1 fails → investigate initialization, loss balance, regularization, motion parameterization (e.g., W4 Fourier head, amplitude-sweep to find the recovery threshold). Analysis: `scratch/w11_s1_recovery_analysis.py`.
