# W10 (T58) — Imposed-motion forward characterization and gain invariance

**Status:** proposed — decisive implementation test before further optimization  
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
