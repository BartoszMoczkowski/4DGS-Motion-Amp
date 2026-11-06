# W9 (T57) — Artifact-only noisy-Gaussian forensics and the E4 gate

**Status:** proposed — highest-priority diagnostic after W8; E4 remains **NO-GO** on current evidence  
**Phase:** 15 (Evidence-Gated Recovery and Redesign)  
**Depends on:** W8 (T56); W4–W6 artifacts and dispatch implementation  
**Experiment:** D1 (existing-artifact decomposition); optional focused single-factor rerun only after diagnosis  
**Gate before W10 or any E4 execution:** Training/offline dispatch parity is established, the noisy-Gaussian mechanism is identified or explicitly bounded, and every quantitative claim uses the W8 evaluator.

---

## 1. Objective

Determine why the E3 rerun visibly contains noisy Gaussians that were not previously apparent, explain the extreme residual trajectories, and decide whether fixed-$K$ W4 is stable enough to justify real-scene E4 split/merge. Start entirely from existing artifacts. Do not launch a full retrain, enable W7 trajectory supervision, amplify motion, or prune suspicious Gaussians as a substitute for diagnosis.

The E3 rerun's reported maximum total displacement of 196.68 mm and p99 of 33.37 mm remain unresolved even though no runaway gate fired. Its 24.88 mm component amplitude remains prior-controlled, and its 19.61 dB PSNR represents a real photometric trade-off relative to E1b.

## 2. Existing-artifact render decomposition

For identical cameras, Gaussian populations, and physical timestamps, render:

1. canonical/static geometry with deformation disabled;
2. combined trained deformation;
3. HexPlane-only deformation;
4. component-only contribution;
5. combined output with diagnostic-only low-opacity and/or high-displacement filtering;
6. any additional branch-ablation required to distinguish cancellation from duplication.

Use W6's shared dispatch and verify numerical agreement between training-time and offline-render deformation before interpreting visual differences. Diagnostic-filtered outputs must be labeled and accompanied by full-scene results.

Produce representative comparisons for every usable camera, including static regions, turbine housing, known noisy regions, and high-displacement Gaussian projections. Videos use 20.004025 fps.

## 3. Suspect-Gaussian evidence table

For each visually localized noisy particle and a representative high-displacement sample, export:

- stable Gaussian identity/index and parent provenance;
- canonical position, opacity, and scale;
- creation/densification iteration and whether it existed before component initialization at iteration 1,000;
- null and component responsibilities;
- component-only, HexPlane-only, and combined trajectories;
- harmonic amplitude/phase and total excursion under the W8 definitions;
- per-camera visibility and projected footprints over time;
- direct-evidence weight versus neighborhood- or smoothness-inferred membership where available.

Correlate visual noise with these attributes. High displacement alone is not proof that a Gaussian is an artifact, and low opacity alone is not permission to delete it.

## 4. Diagnosis matrix and discriminating tests

| Observation | Most likely area | Smallest next test |
|---|---|---|
| Noise exists in canonical render | Geometry/appearance densification, opacity/scale placement, or export | Match suspect IDs to creation events and canonical checkpoint state |
| Canonical clean; combined render noisy | Motion outliers or surface-invalid trajectories | Compare branch trajectories and rendered support for the same IDs |
| Noise mainly HexPlane-only | Free-residual overfitting or insufficiently localized regularization | Inspect residual phasors, off-band energy, spatial support, and regularizer response |
| Noise mainly component-enabled | Responsibility assignment, shared trajectory, or amplitude-prior mismatch | Render component-only support and audit static-looking points with nonzero responsibility |
| New points appear after component warm-up | Component-aware densification or gradient-driven creation | Compare parent/child creation times, gradients, opacity, scale, and inherited responsibilities |
| Training render clean; offline render noisy | Dispatch/export parity regression | Compare positions, rotations/covariances, and RGB at identical physical times |
| Static-looking points acquire component responsibility | Membership optimization/assignment problem | Inspect direct visibility, renderer contribution, responsibility updates, and neighborhood terms |

Rank hypotheses by evidence, not plausibility alone. Each hypothesis receives a confirmed/rejected/inconclusive status and the smallest test that can change that status.

## 5. Minimal correction policy

Only a confirmed mechanism justifies a code/config correction. Candidate corrections include:

- dispatch/export parity repair;
- robust or localized residual regularization rather than indiscriminate stronger global shrinkage;
- robust penalties or bounds for implausible residual trajectories;
- densification schedule or threshold correction;
- responsibility initialization/update correction;
- opacity/scale regularization for confirmed moving floaters;
- independently supported amplitude-prior recalibration.

Every fix must be minimal, covered by a focused regression test, and synchronized between `core` and orchestrator-vendored implementations where applicable. Disabled behavior must remain an exact no-op. Do not merely prune high-displacement or low-opacity Gaussians and declare success.

A full real-scene rerun requires a separate explicit decision and should change one factor relative to the evaluated E3 rerun. Before/after evaluation must use W8 definitions, matched identities where possible, all usable cameras, physical fps, and full-scene plus diagnostic-filtered outputs.

## 6. E4 readiness assessment

Real-scene E4 split/merge remains blocked until all eight conditions are addressed:

1. **Noise root cause:** identified and fixed, or bounded with evidence that it creates no false motion assignment.
2. **Metric reconciliation:** W8 complete; no unexplained baseline-number changes.
3. **Component stability:** no amplitude/responsibility runaway and no inverse amplitude/support drift.
4. **Residual outliers:** the 196.68 mm maximum and 33.37 mm p99 are explained by branch, population, provenance, and mechanism.
5. **Physical evaluation:** agreement improves or is explicitly bounded; current mean absolute phase residual of 21.97° and cam08 amplitude ratio of 0.18 cannot be waived.
6. **Photometric trade-off:** PSNR 19.61 dB versus E1b's approximately 20.45 dB is explicitly considered; do not claim no visual-fidelity cost.
7. **Timing:** determine whether the 3.028 ms learned-offset change (about 6.2° at $f_0$) is correction or compensation.
8. **All-camera inspection:** static regions and high-displacement points inspected at correct physical fps.

W5 synthetic split/merge pilots do not waive these real-scene gates. W9 may conclude `GO`, `NO-GO`, or `INCONCLUSIVE`; insufficient reference tracks cannot be converted into a pass.

## 7. Deliverables and stop conditions

**Deliverables:**

- canonical/HexPlane/component/combined comparisons for representative noisy regions;
- suspect-Gaussian attribute and trajectory table;
- ranked root-cause report with discriminating evidence;
- minimal fixes and regression tests only where justified;
- optional single-factor before/after report if explicitly authorized;
- explicit E4 `GO` / `NO-GO` / `INCONCLUSIVE` recommendation.

**Stop conditions:** any dispatch mismatch blocks physical interpretation; any unexplained population change blocks matched statistics; any amplitude/support runaway, unexamined residual outlier, or diagnostic filtering presented as a production fix blocks E4.
