# W16 (T64) — Physical validation, selective amplification, and metrology

**Status:** proposed — amplification disabled until physical and implementation gates pass  
**Phase:** 15 (Evidence-Gated Recovery and Redesign)  
**Depends on:** W8–W14; any triggered W15 refinements; independent scale work may begin in parallel  
**Experiment:** V1 (held-out physical validation), A1 (selective gain), and M1 (metric-scale reference/recapture)  
**Gate for project success:** One independently supported motion component is stable across views/time/subsets, owns the target-band motion in the shared branch, leaves validated static regions unchanged, and scales alone under amplification. Metric amplitude additionally requires independent scale evidence.

---

## 1. Objective

Convert reconstruction output into a defensible measurement and editing result. Success is not the most attractive video or the largest number of components. The first acceptable outcome is one validated rigid-housing component with stable fundamental phase, conservative soft support, bounded residual contamination, and controlled amplification.

Every conclusion must be `PASS`, `FAIL`, or `INCONCLUSIVE` with support and uncertainty. Pixel-space optical validation and metric amplitude validation are separate claims.

## 2. Preregistered validation battery

Use W8's versioned protocol and freeze thresholds before inspecting the comparison being judged.

### 2.1 Implementation invariants

- Training, rendering, extraction, and amplification trajectories match to numerical tolerance.
- Gain 1 reproduces the unamplified combined render.
- Gain 0 and gain $\gamma$ affect only the declared component.
- Full-scene and labeled diagnostic-filtered results are both available.
- Gaussian population, branch, resolved config, and provenance are explicit.

### 2.2 Physical and optical evidence

The initial research-proposed gate is at least three independent rigid patches across at least three views, with real-track $R^2\geq0.50$, amplitude ratio 0.80–1.25, and absolute phase residual $\leq10^\circ$. W8 determines whether this stricter protocol is adopted; historical comparisons retain their original approximately ±30% amplitude criterion and never silently lower quality thresholds.

Also require:

- significant full-waveform and complex-vector agreement, not only matching amplitude;
- no significant target-band increase in validated static patches relative to noise/common-mode controls;
- stable component trajectory/support within preregistered bootstrap bounds;
- shared-branch target ownership with residual fundamental small relative to component and uncertainty;
- no inverse amplitude/support runaway;
- repeatable independent 2D spatial-mode support where available.

Insufficient real-track quality or visibility yields `INCONCLUSIVE`, not a clean falsification or pass.

## 3. Robustness evaluation

Repeat fitting and evaluation with:

- leave-one-camera-out across several cameras;
- held-out temporal windows and beginning/middle/end subsets;
- local-seed and Gaussian-subset bootstraps;
- frozen versus learnable offsets when W15 timing is triggered;
- full versus diagnostic-filtered populations for artifact localization;
- parent/child populations after any densification or E4 operation.

Evaluate per camera and per time window before aggregation. Do not average strong and weak views into a single success badge. A model that only works with every camera and every Gaussian present is not ready for physical amplification.

## 4. Selective amplification protocol

1. Freeze validated component trajectory and soft responsibilities.
2. Keep residual jitter, null-assigned geometry, appearance, and unrelated static structure unchanged.
3. Use continuous responsibilities or a conservative confidence transform at boundaries.
4. Render component-only, residual-only, combined, static-region, and boundary-ablation controls.
5. Sweep gain 0, 1, and preregistered $\gamma$ values through the W10-verified dispatch.
6. Verify that only component displacement scales and that no halo, orientation artifact, or compensating residual appears.
7. Preserve the unamplified reference and complete manifest/config/artifact provenance.

Amplification remains disabled if membership, static safety, branch attribution, or gain invariants fail. Phase-based display gain is a visualization choice, not metric amplitude ground truth.

## 5. Independent metric-scale validation

The 24.88 mm E3-rerun amplitude is prior-controlled. Do not report it as mechanical truth.

Acceptable scale evidence includes:

- calibrated multi-view triangulation of several rigid-housing features with a trustworthy known-length constraint;
- an appropriately mounted accelerometer with axis alignment and known-frequency phasor conversion $A=a/(2\pi f_0)^2$;
- a laser Doppler vibrometer where optical access and surface conditions permit;
- a controlled shaker experiment with known displacement, direction, frequency, and phase.

Propagate calibration, feature localization, camera-time, direction, and sensor uncertainty into the amplitude comparison. If optical agreement passes but scale uncertainty remains too large, report **pixel-validated motion with unresolved metric amplitude**.

## 6. Recapture track

Recapture planning can proceed in parallel and does not delay existing-footage diagnostics. It becomes the highest-value path if synthetic recovery passes but real raw target-band evidence is weak or contaminated.

Prioritize:

1. hardware trigger/genlock where supported, plus repeated common flashes at beginning and end;
2. actual exposure/readout event logging and row-timing calibration where needed;
3. locked exposure, gain, white balance, focus, and sharpening;
4. original high-bitrate or lossless streams without repeated transcoding;
5. rigid camera mounts isolated from machine vibration;
6. high-contrast rigid targets without obscuring natural texture;
7. surveyed known length and an accelerometer, vibrometer, or controlled shaker;
8. higher frame rate if harmonic recovery is a real objective;
9. operating speed, imbalance configuration, temperature, and sensor-channel records.

Higher resolution alone does not resolve synchronization, association, or metric observability.

## 7. Outcome and fallback policy

- **Validated pixel and metric motion:** enable conservative selective amplification within uncertainty.
- **Validated pixel motion, unresolved scale:** retain pixel-space results and avoid millimetric claims.
- **Strong 2D modes but failed 4D recovery:** guide constrained multi-view triangulation/component fitting with the 2D evidence.
- **Strong synthetic recovery but weak real evidence:** prioritize recapture and physical sensing.
- **Only some cameras pass:** report camera-specific observability and use leave-one-out evidence rather than averaging failures away.
- **Static regions move coherently:** investigate egomotion, timing, and common mode before changing membership.

## 8. Deliverables and stop conditions

**Deliverables:**

- frozen V1 validation report with per-camera/time/support uncertainty;
- bootstrap and leave-one-out robustness bundle;
- A1 selective-amplification renders and exact gain-invariant tests;
- independent scale comparison or explicit unresolved-scale statement;
- M1 recapture/metrology protocol where required;
- final accept/reject/inconclusive decision for the first motion component.

**Stop conditions:** any failed dispatch/gain invariant, static-region invention, residual ownership/cancellation, unstable membership, inadequate reference evidence presented as a pass, or unsupported metric-scale claim blocks delivery of validated amplified motion.
