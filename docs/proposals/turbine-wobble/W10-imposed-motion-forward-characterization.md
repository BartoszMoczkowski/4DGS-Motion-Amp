# W10 (T58) — Imposed-motion forward characterization and gain invariance

**Status:** implemented — S0 forward gates PASS on the shared dispatch; paired 200/400/800-bin grid ablation launched (reduced, preregistered budget)  
**Phase:** 15 (Evidence-Gated Recovery and Redesign)  
**Depends on:** W8 (T56); dispatch-parity portion of W9 (T57)  
**Experiment:** S0 (known imposed motion, initially no discovery/training)  
**Gate before W11:** The implemented forward, extraction, and amplification paths preserve known fundamental amplitude, phase, waveform, and branch identity within preregistered tolerances, or the specific implementation defect is repaired and retested.

---

## 1. Objective

Bypass motion discovery and determine whether the code can express and export a known small vibration. This separates implementation attenuation, timestamp/interpolation errors, branch coupling, and export mismatch from optimization or observability failures.

A passing PSNR or a spectral peak at the configured oscillator frequency is not sufficient. The test must recover the imposed complex trajectory and waveform through the same dispatch used by training, offline rendering, trajectory extraction, and amplification.

## 2. Deterministic imposed-motion fixtures

Implement fixtures that impose a known $f_0=5.690745$ Hz displacement on selected Gaussians or one known component, including:

1. component-only sinusoidal translation;
2. residual-only sinusoidal translation;
3. combined component and residual motion with known sums, cancellation, and phase differences;
4. small-angle rigid rotation with known center and axis;
5. static/null-assigned controls that must not acquire component motion;
6. off-grid evaluation times in addition to exact nonuniform camera timestamps.

Use projected amplitudes representative of the real 0.1–0.7 px regime and scene-space amplitudes independent of the current 25 mm prior. Freeze appearance, camera poses, and Gaussian population unless a specific test varies them.

## 3. Forward-response measurements

For every branch and dispatch consumer, measure:

- fundamental complex gain and amplitude ratio;
- wrapped phase error and equivalent time shift;
- full-waveform residual and harmonic/off-target distortion;
- static-region and null-responsibility response;
- component-versus-residual target-band attribution;
- positions, rotations, and covariance/orientation consistency;
- training render, offline render, extraction, and amplification parity.

Provisional imposed-fundamental gates are amplitude gain within **0.95–1.05**, absolute phase error below **2°**, and no material off-target component at evaluation times. Dispatch identities and gain invariants should pass to numerical tolerance. Any relaxation must be preregistered and justified by the measurement setup, not chosen after observing a failure.

## 4. Gain-invariance tests

Through one production dispatch path, verify:

1. **Gain 0:** component contribution is removed exactly and the appropriate canonical/residual control is reproduced.
2. **Gain 1:** output reproduces the unamplified combined model exactly.
3. **Gain $\gamma$:** only validated component displacement scales by $\gamma$; residual jitter, null-assigned geometry, appearance, and unrelated static structure remain unchanged.
4. **Branch isolation:** component-only and residual-only exports sum or compose exactly as specified by the forward model, with no hidden double application.

These are code-behavior tests, not statistical physical gates.

## 5. Temporal-grid characterization

First confirm the resolved temporal grid and timestamp normalization of the actual E3 rerun. If the recorded $[64,64,64,200]$ configuration is present, evaluate the concern directly rather than assuming that more bins will solve recovery.

### 5.1 Analytic interpolation isolation

- Initialize analytic scalar temporal grids at 200, 400, and 800 bins.
- Evaluate the known sinusoid without fitting at grid nodes, off-grid times, and exact camera timestamps.
- Record amplitude response, phase, and waveform distortion.
- Keep sequence duration versus first-to-last span conventions explicit.

The scalar linear-interpolation response is a diagnostic model, not a strict bound on the complete HexPlane-plus-decoder network.

### 5.2 Paired optimization ablation

Only after analytic and imposed-forward behavior is understood, run a small paired training comparison at 200/400/800 bins with identical supervision, population, optimization budget, seeds, and evaluation. Measure learned compensation, component retention, residual response, static leakage, and rendering quality.

Do not select a grid solely by best PSNR.

## 6. Failure-directed repairs

- **Timestamp/normalization failure:** repair physical-time conversion and add adversarial normalized-time tests.
- **Interpolation failure:** correct interpolation or select a justified grid/basis through S0 evidence.
- **Branch-sum/cancellation failure:** repair dispatch and branch export before training.
- **Rotation/covariance failure:** make shared rigid transforms consistent for centers and orientations/covariances.
- **Amplification failure:** keep amplification disabled until gain invariants pass.
- **Training/offline mismatch:** return to W9 parity repair; do not interpret offline videos physically.

## 7. Deliverables and stop conditions

**Deliverables:**

- reusable imposed-motion fixture suite;
- branch/dispatch forward-response report;
- exact gain-invariance regression tests;
- analytic and paired 200/400/800-bin grid audit;
- minimal implementation repairs for confirmed defects;
- clear pass/fail decision on whether optimization experiments may proceed.

**Stop conditions:** a failed imposed-motion test blocks W11 recovery experiments and all architecture comparisons. Increasing model capacity, enabling E4, or tuning amplitude priors is prohibited as a workaround for an unresolved forward defect.

---

## 8. Implementation status (2026-11-07)

### S0 forward characterization — delivered, all gates PASS

- **Fixture suite:** `core/scene/imposed_motion.py` — deterministic imposed signals (component-only sinusoidal translation, residual-only translation, combined sum/cancellation/90°-quadrature, small-angle rigid rotation about a known pivot, static null controls) evaluated at nonuniform camera timestamps plus off-grid times, through the shared `dispatch_deformation` used by training, offline rendering, trajectory extraction, and amplification. CPU-only (no CUDA), reused by the sandbox tests and both report scripts.
- **Gain primitive:** `dispatch_deformation(..., component_gain=1.0)` and `MotionComponents.apply_deformation(..., gain=1.0)` — default is bit-identical to the legacy path (tested); 0.0 removes the component exactly; γ scales only the component displacement (also the W16 selective-amplification primitive).
- **Forward-response report:** `scripts/w10_forward_response.py` → `runs/w10_s0_forward_response/` (`forward_response.json`, `report.md`). All fixtures pass the preregistered gates: amplitude ratio within 0.95–1.05 (observed 0.9999–1.0000), |phase| < 2° (observed ≤ 0.001°), off-target fraction < 0.01 (observed ≤ 1.6e-09); cancellation fixture silent to 2.4e-07 m (float32 residue); static control exact; rotation amplitude ratio 1.000 ± 0.05.
- **Exact-identity regression tests:** `orchestrator/tests/test_w10_imposed_motion.py` (10 tests) — gain 0/1/γ identities, branch composition `combined = hexplane + (component − canonical)` with no double application, default-path bit-equality, off-grid/nonuniform timestamp recovery.

### §5 Temporal-grid characterization

- **E3-rerun grid confirmed:** kplanes time resolution is **[64, 64, 64, 300]** (not 200).
- **Analytic interpolation audit:** `scripts/w10_grid_audit.py` → `runs/w10_s0_forward_response/grid_audit.{json,md}`. Scalar linear interpolation of the 5.690745 Hz fundamental at camera timestamps: amplitude gain **0.62 (200 bins) / 0.81 (300 bins — the E3-rerun's grid) / 0.89 (400) / 0.97 (800)**, phase error ≤ 0.8°, off-target fraction 13% / 1.4% / 0.35% / 0.02%. Diagnostic model only, not a bound on the learned HexPlane basis — but strong preregistered motivation for the paired ablation.
- **Paired training ablation (§5.2):** three runs on the real turbine scene, identical E3 configuration except `resolution[3]` ∈ {200, 400, 800}, **preregistered reduced budget of 6000 iterations** (ramp completes at 3000; identical across variants), the E3-rerun (300 bins, 15000 iterations) as the in-ladder reference. Runs live under `runs/w10_grid_ablation/`; per-variant component amplitude/responsibility, W8 branch metrics, static leakage, and held-out PSNR are compared after completion. Grid choice will not be made by PSNR alone.

### Stop-condition status

No forward defect found at the dispatch level; §6 repairs are not triggered by S0. If the paired ablation shows grid-driven amplitude bias consistent with the analytic prediction, the interpolation/grid question moves to W13/W15 (justified grid/basis selection) rather than a dispatch repair.
