# W11 (T59) — Staged synthetic recovery and independent real-data observability

**Status:** in progress — S1 first result FAILS recovery gates (decisive); O1 audit and a 15000-iteration budget confirmation running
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

## 6. Deliverables and stop conditions

**Deliverables:**

- reproducible S1–S8 synthetic suite with ground truth and paired configs;
- per-stage recovery and failure-attribution report;
- O1 multi-patch optical and full-field modal audit;
- static, compression, photometric, and row-phase control report;
- explicit model-versus-observation decision for W12 and any recapture planning.

**Stop conditions:** an S0 failure invalidates the suite; changing several factors without paired controls invalidates attribution; low-quality reference tracks cannot support a physical pass; unstable real target-band evidence blocks claims that a higher-capacity model solved recovery.

---

## 7. Implementation status (2026-11-07)

### Synthetic harness (S-stages)

- `scripts/w11_synth_scene.py` — deterministic scene generator per the §2 contract: the REAL ten-camera poses and per-camera physical timestamps; a textured axis-aligned room fitted to the camera/housing bounding box with an empirical visibility loop (the moving housing must win the z-buffer ≥800 px in every camera); one rigid textured housing (0.7 × 0.44 m) at the deepest all-camera-visible point, translating sinusoidally at 5.690745 Hz, amplitude 0.36 mm → 0.37–0.55 px projected (contract 0.1–0.7 px); 24k initial points; exact GT motion/membership in `gt.json`. Renderer: exact texture→pixel homography from pipeline-projected corners + camera-frame plane depth (avoids the pipeline's non-pinhole `full_proj_transform`), bilinear sampling. Training runs through the production `train.py` unmodified (W4 component config, fixed offsets, motion-mask weighting off, motion components on).
- `scripts/w11_eval_recovery.py` — component amplitude/phase/direction vs GT, responsibility ARI vs GT membership (recovered through densification by nearest initial point, ≤7.5 cm; unmatched floaters excluded), static leakage, moving-band dominance. Preregistered gates: amplitude ratio 0.8–1.25, phase ≤10°, ARI ≥0.8, background p99 <0.1 mm, component band dominant on moving points.

### S1 first result (6000 iterations, preregistered budget): **FAILS — and the failure is decisive**

| Gate | Result | Verdict |
|---|---|---|
| Amplitude ratio 0.8–1.25 | 2.93 (learned 1.055 mm vs GT 0.36 mm) | FAIL |
| Phase ≤10° | 63.4° | FAIL |
| Direction (axis cos) | −0.07 (near-orthogonal) | FAIL |
| Responsibility ARI ≥0.8 | ≈0.0001 (q undifferentiated: 0.298 moving vs 0.308 static) | FAIL |
| Static leakage <0.1 mm p99 | 1.49 mm via the component | FAIL |
| Component band dominant on movers | moving component p50 0.65 mm vs residual 0.03 mm | PASS |

Interpretation per §5(1): the failure is in **initialization, loss balance, regularization, or motion parameterization** — not the observation process. Even with perfect timing, clean textures, a single rigid mode, and no occlusion, the W4 shared component over-amplifies ~3×, gets phase and axis structurally wrong, assigns responsibilities at chance level, and smears ~0.9 mm into static background — while still concentrating the movers' energy in its band (HexPlane residual stays nearly silent on movers). This is the direct evidence motivating the W12 normalized shared SE(3)/Fourier redesign; S2–S8 cannot pass against this base machinery and should be re-run after it.

Secondary finding: densification produced ~65% off-surface floaters even in this perfect synthetic scene (21.5k/61k matched to GT surfaces) — the degeneracy W9 documented on real captures is an upstream densification behavior, not data-specific.

Non-convergence check: the 15000-iteration confirmation run (identical except budget, PSNR 34.4) **also fails every recovery gate, worse on amplitude** — ratio 2.93 → 4.19, phase 63° → 35° (different wrong answer), axis still near-orthogonal (cos 0.05), ARI still 0, background component-leakage 0.59 mm p50. The HexPlane residual keeps the background cleanly static (0.009 mm p50); the component smears motion everywhere with undifferentiated responsibilities (q ≈ 0.28–0.29 on both classes). More budget improves appearance while the motion estimate drifts further from GT — under-convergence is ruled out; the defect is in the motion parameterization/loss balance. This closes the S1 question and feeds W12 directly.

**S1 verdict: perfect-case recoverability is NOT established with the current W4 component machinery.** Per the §5 decision logic the failure is model-side (initialization / loss balance / regularization / motion parameterization), while O1 shows the real observation process carries repeatable target-band structure. W12 (normalized shared SE(3)/Fourier motion) is the designated next step, with S2–S8 to be re-run against the redesigned machinery; the synthetic harness and GT contract are reusable as-is.

### O1 existing-footage audit

- `scripts/w11_o1_phasor_maps.py` — per-pixel single-bin DFT phasor maps at f0 with actual per-camera physical timestamps; window-split repeatability (amplitude correlation + normalized phase coherence); static-region floor via the capture's 6–9 Hz motion-mask priors; preregistered REPEATABLE / ABSENT / CONTAMINATED / INCONCLUSIVE classification. Maps are independent spatial evidence only (§4.2) and lower no optical gate.
- **O1 result (2026-11-07, cam01/cam02/cam09 audited):**
  - **cam02: REPEATABLE** — 472k significant pixels, window amplitude correlation 0.997, phase coherence 0.999, motion-region median amplitude 4.23 gray levels vs 0.16 static floor (26×). The amplitude map lights up the turbine front face and frame edges with the background dark.
  - **cam09: REPEATABLE** — 453k significant pixels, correlation 0.997, coherence 0.998, 3.31 vs 0.16 (21×).
  - **cam01: ABSENT by the preregistered rule** (motion-region median 0.40 gray levels vs 0.13 static; ratio 2.99 at the >3.0 threshold — borderline weak, coherent but near the noise floor).
  - The remaining seven cameras are not yet audited; coverage is incomplete. Verdict: **real target-band evidence is repeatable and spatially structured in the strong audited views** — the footage genuinely contains coherent f0 motion, independent of any 4DGS model.
- Prior W2/W8 optical tracks remain: three-view partial support, most cameras rejected on R²/amplitude — recorded as INCONCLUSIVE, not negative evidence (§4.1). The full-field maps and the patch tracks are consistent: strong views carry real coherent energy; weak views stay weak.
- Decision-logic consequence (§5.4): real 2D modes are strong while 4D recovery fails (S1) — the modes should guide constrained multi-view triangulation or component fitting in W12/W14 rather than raising deformation capacity.
