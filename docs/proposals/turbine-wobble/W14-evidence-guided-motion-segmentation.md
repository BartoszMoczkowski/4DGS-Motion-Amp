# W14 (T62) — Evidence-guided candidate generation and soft motion segmentation

**Status:** proposed — only after trajectories are credible  
**Phase:** 15 (Evidence-Gated Recovery and Redesign)  
**Depends on:** W11 (T59), W12 (T60), and W13 (T61)  
**Experiment:** H3 (candidate/refinement comparison on synthetic and validated real populations)  
**Gate before W15 model-order growth:** Candidate groups recover known synthetic mechanics and remain stable under camera, time-window, seed, and Gaussian-subset resampling, with explicit null mass, uncertainty, and direct-evidence coverage.

---

## 1. Objective

Reorganize segmentation around validated motion hypotheses rather than treating each existing implementation as an end-to-end labeling recipe. Gaussians remain suitable carriers of motion groups, but association must account for alpha compositing, visibility, scale, densification, and mechanical consistency.

The desired output is a **motion-coherent Gaussian group suitable for controlled amplification**, not merely a clean semantic mask or visually neat partition.

## 2. Role of existing implementations

| Existing method | Retain | Replace or constrain |
|---|---|---|
| `rigid` | Spatial graph and connected-component utilities | Pairwise-distance variation as the main rigid-motion target; ideal common rigid translation/rotation leaves pairwise distances invariant |
| `rigid2` | Target-band features and noise-floor diagnostics | Global magnitude/z-score thresholds without complex coherence and background controls |
| `kabsch` | Weighted Procrustes and soft rigid-mixture estimation | One global initialization, outlier-dominated EM, or BIC-only physical model selection |
| `multicut` | Boundary refinement from meaningful affinities | Use before reliable candidates exist or affinities dominated by RGB/proximity |
| `mbs` | Joint correspondence/segmentation concept and experimental affinities | Unvalidated MotNet transfer, tiny-flow subsampling, and final 3-NN label propagation |

All methods use the same W8 population definitions, physical timestamps, branch-specific trajectories, quality reporting, and synthetic/real evaluation.

## 3. Feature construction

For every persistent Gaussian, compute visibility-weighted complex target-band coefficients using actual physical timestamps:

$$
z_i=\frac{\sum_n w_{in}x_i(t_n)e^{-j2\pi f_0t_n}}{\sum_n w_{in}}.
$$

Feature groups include:

- amplitude $|z_i|$, wrapped phase, displacement direction, and full-waveform residual;
- off-band energy and target/off-band ratio;
- component-only, residual-only, and combined phasors separately;
- weighted SE(3)/Kabsch residual and local transform coherence;
- low-rank trajectory coefficients and sparse-subspace features;
- opacity, scale, projected footprint, visibility, and direct-evidence weight;
- parent/creation provenance and responsibility inheritance;
- optional semantic identity evidence kept separate from mechanical responsibility;
- independent 2D mode-support agreement from O1.

A high phasor must not hide that its motion came from the wrong branch.

## 4. Candidate-and-validation pipeline

1. **Freeze population and dispatch:** use matched IDs, physical times, and one deformation path.
2. **Audit canonical and branch motion:** retain canonical, residual, component, combined, and labeled diagnostic-filtered controls.
3. **Build independent 2D controls:** rigid tracks, background/egomotion, compression phasors, and full-field target-band modes.
4. **Compute 3D features:** complex phasors, low-rank coefficients, rigid residuals, visibility, scale, and provenance.
5. **Seed many local models:** choose high-quality seeds across space and phase; fit robust local SE(3)/RANSAC-like candidates and low-rank/subspace candidates.
6. **Prune by held-out evidence:** reject candidates with cross-view phase disagreement, static common-mode agreement, unstable support, or residual-owned target motion.
7. **Alternate soft estimation:** use W13 trajectory and responsibility updates with null and outlier states.
8. **Refine boundaries:** apply motion-aware multicut or spectral partitioning only after candidates are supported.
9. **Re-estimate all responsibilities:** replace propagated nearest-neighbor labels with direct-evidence responsibility estimates and uncertainty.
10. **Select model order physically:** prefer the smallest $K$ that improves held-out optical/modal evidence without new static motion.

Low-rank trajectory similarity is candidate evidence, not proof of a rigid body. Semantic similarity is spatial support, not mechanical truth.

## 5. Boundary, scale, and provenance policy

- Preserve soft responsibilities and entropy during analysis.
- For visualization, use maximum responsibility only above a declared threshold; show other points as null/uncertain.
- For amplification, use continuous responsibility or a conservative confidence transform, never an unverified hard nearest-neighbor label.
- Record each Gaussian's projected footprint and renderer contribution.
- Consider splitting a large Gaussian when different portions of its support require incompatible motions; child responsibilities receive cautious inherited priors and are re-estimated from new evidence.
- Aggregate merge responsibilities by rendered contribution, not unweighted averages.
- Every split/merge reruns matched-identity, parent/child, static-region, and branch-attribution checks.

Diagnostic quality filtering may aid analysis but cannot define the final full-scene result.

## 6. Model-order and acceptance policy

Start with $K=1$ physical component plus null. Add a component only when it has:

1. repeatable held-out complex-error improvement;
2. distinct spatial mode or rigid trajectory;
3. stable support across seeds and camera/time/Gaussian subsets;
4. adequate direct visibility and no amplitude/support runaway;
5. no new static-region target-band motion;
6. controllable target-band ownership in the shared branch.

BIC sweeps remain diagnostics, not final physical model selection. A second component that splits by camera visibility or appearance is rejected or inconclusive.

## 7. Metrics and tests

### Synthetic

- ARI/NMI, boundary F-score, null/outlier recall, and responsibility calibration;
- trajectory/transform, amplitude, phase, and waveform errors;
- adjacent-body boundaries and large-Gaussian support crossings;
- densification parent/child truth;
- stability across noise, camera, timing, compression, and visibility conditions.

### Real

- complex cross-view consistency and leave-one-camera-out support;
- rigid residual relative to measured noise;
- independent 2D mode overlap;
- static-region leakage and common-mode residual;
- component-versus-residual target-band energy;
- bootstrap support overlap, null mass, and amplitude stability;
- gain 0/1/$\gamma$ invariance on the final memberships.

## 8. Deliverables and stop conditions

**Deliverables:**

- branch-aware phasor/rigid/low-rank feature extractor;
- local robust candidate generator and held-out candidate pruning;
- W13-compatible soft refinement and motion-aware boundary stage;
- direct-evidence responsibility re-estimation and uncertainty schema;
- synthetic and real H3 comparison against corrected existing baselines.

**Stop conditions:** unvalidated trajectories, final 3-NN label authority, semantic masks used as rigid truth, global thresholds without controls, unstable support, static-region motion, or high ARI accompanied by wrong amplitude/phase blocks physical acceptance and amplification.
