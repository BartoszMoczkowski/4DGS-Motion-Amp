# W15 (T63) — Conditional timing, model-order, and densification refinements

**Status:** proposed — all capabilities conditional and disabled by default  
**Phase:** 15 (Evidence-Gated Recovery and Redesign)  
**Depends on:** W9 (T57) for E4 readiness; W10–W14 for any interaction with the redesigned motion model  
**Experiments:** Dedicated single-factor tests, including real-scene E4 only if its gates pass  
**Gate before W16:** Every enabled temporal or structural degree of freedom has a dedicated synthetic test, a real-data acceptance gate, and evidence that it improves held-out physical behavior without static or branch compensation.

---

## 1. Objective

Prevent optional model freedom from becoming an uncontrolled way to explain timing, appearance, membership, or reconstruction errors. W15 is not a bundle of features to enable together. Each subsection is an independent experiment triggered by a specific diagnostic and rejected when its independent evidence does not improve.

Preserve all Phase 14 defaults: W7 trajectory supervision remains deferred, hard spatial gates remain off, null remains unassigned rather than static, and the fundamental remains the only initial turbine harmonic.

## 2. Real-scene E4 split/merge

E4 remains blocked until W9's eight real-scene gates are satisfied and W10 dispatch/gain invariants pass. Synthetic W5 pilots alone are insufficient.

If authorized:

1. Run reversible split/merge as one new factor relative to the selected fixed-$K$ configuration.
2. Require a distinct spatial/trajectory hypothesis for every proposed component.
3. Evaluate held-out complex optical error, spatial mode support, static safety, component/residual attribution, and PSNR/SSIM.
4. Preserve exact model/optimizer/scheduler/RNG rollback and rejection cooldown.
5. Record parent/child identity and cautious responsibility inheritance.
6. Re-run matched-identity and full-population W8 evaluation after every accepted operation.
7. Reject components that divide support by camera visibility or appearance rather than mechanics.

A W9 `NO-GO` or `INCONCLUSIVE` cannot be overridden by a better-looking video.

## 3. Guarded camera-offset refinement

Use sidecar timestamps as the initialization and anchor. The sidecar event meaning and absolute exposure-instant truth remain separate questions.

For a timing experiment:

1. Freeze the motion basis during an offset step and freeze offsets during the next motion step.
2. Use only high-certainty, point-specific rigid-housing associations; never scene-wide mean trajectory supervision.
3. Keep cam01 anchored and retain the configurable sidecar prior and separate learning rate.
4. Accept offset changes only if several independent patches improve in held-out cameras without static-motion growth or compensating residual phasors.
5. Report per-camera offset, phase-equivalent change, prior loss, and held-out evidence.

The E3 rerun's 3.028 ms change is a hypothesis to test, not an established synchronization correction. A phase residual is not automatically a camera timing error.

## 4. Timing drift

Keep drift disabled unless beginning-versus-end common-event or track evidence supports it. Do not enable offset and drift simultaneously by default. A drift experiment must show that the additional parameter is identifiable and improves held-out beginning/middle/end behavior rather than absorbing non-stationary motion or appearance error.

## 5. Rolling shutter and exposure integration

### Rolling-shutter trigger

Require repeatable phase-versus-row evidence on multiple rigid patches, or flash-based row-timing calibration. Control for spatial-mode phase, camera motion, timestamp convention, and compression. Only then assign row-dependent observation times in the renderer.

### Exposure trigger

Use mid-exposure timestamps as the default observation model. Ideal 10 ms exposure attenuation at 5.690745 Hz is only about 0.532%, insufficient by itself to explain the observed fundamental collapse. Add exposure-integrated rendering only if metadata or blur measurements contradict the nominal exposure model or a targeted synthetic/real test shows material benefit.

## 6. Provenance-aware densification

Densification is a segmentation and measurement event, not housekeeping.

- Record stable parent ID, operation, iteration, canonical attributes, responsibilities, and branch weights.
- Children inherit cautious responsibility/component priors unless a documented split test supports a different initialization.
- Drive dynamic-region densification by reproducible reconstruction need rather than large temporal gradients alone.
- After densification, rerun parent/child and matched-identity branch evaluation.
- Distinguish canonical noise, deformation-revealed noise, and densification-created noise using W9's decomposition.

Large Gaussians crossing mechanical boundaries require scale/support analysis; low-opacity points require visibility-weighted rather than automatic deletion.

## 7. Additional components and harmonics

Start with $K=1$. Additional components require W14's physical model-order gates and repeatable held-out improvement. Additional harmonics are not justified on the current per-camera data merely because they reduce reconstruction loss: the second and third harmonics exceed per-camera Nyquist and their fitted aliases are not independent physical measurements.

If harmonic recovery becomes an objective, prioritize higher-rate synchronized recapture and a dedicated aliasing/observability test.

## 8. W7 trajectory supervision

W7 remains a contingency, not a fallback for unclear W4/W12 behavior. Enable only if a remaining amplitude/phase deficit is independently established and every track is point-specific, certainty-weighted, and associated with the relevant component. Static-region growth, offset compensation, or a broad scene-wide loss immediately disables the experiment.

## 9. Required tests and deliverables

**Per-feature tests:**

- one-factor synthetic recovery with known timing/model-order/densification truth;
- exact disabled no-op and checkpoint/resume behavior;
- leave-one-camera-out and temporal-window real evaluation;
- static-region, residual-phasor, and component-stability controls;
- full provenance and parent/child audit where applicable.

**Deliverables:**

- feature-specific trigger/evidence record;
- isolated preset and paired comparison for each authorized refinement;
- real-scene E4 decision and, only if approved, execution report;
- guarded timing/drift/rolling-shutter/exposure reports when triggered;
- provenance-aware densification and model-order audit.

**Stop conditions:** enabling several freedoms together, accepting training-loss improvement without held-out physical support, timing changes that worsen independent phase/static behavior, or split/merge operations that alter labels without provenance blocks W16 validation.
