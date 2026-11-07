# W9 (T57) — Artifact-only noisy-Gaussian forensics and the E4 gate

**Status:** forensics complete — noise mechanism identified, residual outliers explained, renders/footprints delivered; E4 remains **NO-GO**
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

---

## 8. Branch-export implementation status (2026-11-06)

Implemented `scripts/export_w9_branch_trajectories.py` as a separate diagnostic exporter. It uses the shared fine-stage dispatch in `core/scene/deformation_dispatch.py` and `core/utils/render_utils.py`; the default `combined` path retains its legacy behavior. The exporter does not train, render, amplify motion, or modify baseline trajectory artifacts.

The E3-rerun artifact is `runs/w9_branch_exports/turbine_r1_missing_6_w4_e3-9b471697/branch_trajectories.npz`:

- full checkpoint population: 74,214 Gaussians, matching the 74,214-row legacy trajectory population;
- 261 samples at capture frame spacing, with normalized and physical time arrays; capture duration is 13.04737401008606 s and first-to-last span is 12.997384071350098 s;
- combined (`traj`), HexPlane-only, and component-only position arrays, plus canonical positions, activated opacity/scale, and component/null responsibilities;
- deterministic checkpoint-scoped IDs derived from the PLY checkpoint hash, vertex index, and exact vertex bytes. These are not persistent training IDs or cross-run matches;
- empty parent IDs, `creation_iteration=-1`, and `existed_before_component_init=-1` preserve unrecoverable historical provenance as unknown;
- independently sampled branches satisfy `combined = HexPlane + (component_only - canonical)` with maximum absolute float32 round-off 3.814697265625e-06 m, below the declared 1e-05 m tolerance;
- the baseline `trajectories.npz` SHA-256 was unchanged by export.

W8 evaluator 1.1.0 ingests these arrays only when present, verifies their capture clock and decomposition, evaluates every actual full-population branch, and populates suspect scale/responsibility fields. Cross-run matched comparisons remain inconclusive without an explicit match table. New 261-sample artifacts are not substituted into the legacy 160-sample metric reproduction.

### E3-rerun full-population trajectory results

All values below use the frozen W8 physical-time definitions. Harmonic values are p50 / p90 / p99 / maximum in mm; excursion is the maximum over Gaussians of the mean-anchored total excursion, not harmonic amplitude.

| Branch | Target-band harmonic amplitude (mm) | Maximum total excursion (mm) |
|---|---:|---:|
| Canonical | 0 / 0 / 0 / 0 | 0 |
| HexPlane-only | 0.385709 / 1.349212 / 3.666645 / 15.137220 | 79.050477 |
| Component-only | 1.269238 / 5.873609 / 30.235190 / 191.751933 | 192.052241 |
| Combined | 1.449834 / 6.067378 / 30.396994 / 191.545358 | 195.926020 |

The largest harmonic outliers are therefore observed predominantly in the component-enabled contribution, while the HexPlane-only maximum is smaller but not zero. This is a diagnostic observation, not yet a root-cause finding: per-camera visibility, projected support, direct-evidence membership, and canonical/branch renders remain necessary. The exporter and CPU dispatch-parity tests do not by themselves establish rendered RGB parity.

### Remaining W9 gates

- Render canonical/HexPlane/component/combined and diagnostic-filtered comparisons at identical cameras and physical timestamps.
- Export per-camera visibility and projected footprints and localize the suspect Gaussians in those renders.
- Recover or explicitly bound optical patch/tracker provenance and direct-evidence membership.
- Keep historical parent/creation provenance unknown unless independent evidence becomes available.
- Do not construct cross-run matched statistics without an explicit ID match table; branch coverage currently exists only for E3-rerun.
- E4 remains **NO-GO**. This export does not clear the noise-root-cause, all-camera, photometric, timing, or physical-evaluation gates.

---

## 9. Forensics results and E4 gate decision (2026-11-07)

Full report with evidence pointers: `runs/w9_branch_exports/turbine_r1_missing_6_w4_e3-9b471697/diagnosis_report.md`. New tooling: `scripts/render_w9_branch_comparisons.py` (branch + labeled diagnostic-filter renders for all 10 cameras at 20.004025 fps, hashed manifest), `scripts/export_w9_suspect_footprints.py`, `scripts/export_w9_canonical_visibility.py` (CPU-sandbox tested).

### Render decomposition (delivers the §2/§8 render gates)

For the E3-rerun at identical cameras and physical timestamps: canonical renders are needle chaos; HexPlane-only renders retain a recognizable turbine with residual streaks; component-only renders are near-total chaos; combined renders are recognizable with residual streaks. The two labeled combined-branch filters (`drop_opacity` < 0.1, `drop_excursion` > 33.37 mm) change still frames little — consistent with the population analysis below. Projection math was validated by overlaying in-view canonical points onto the real cam01 frame (they land on the turbine).

### Suspect-Gaussian evidence (delivers the §3 table)

The top-51 suspects by component-only harmonic amplitude / excursion (81–192 mm) are **all invisible in every camera**: canonical positions 8–68 m from the origin, opacity 0.75–1.0, component responsibility up to 0.47. Full-population canonical visibility: only **1,528 / 74,214** Gaussians project into any camera. In-view Gaussians are giant anisotropic needles (activated scale p50 = 27 cm, p99 = 7.0 m). The remaining 72,686 are off-scene (median opacity 0.998), including **88 monsters with scale > 5 m (max 103 m) behind the cameras**. Ablating the 88 monsters removes the giant screen-crossing streaks; rendering monsters alone reproduces them — a direct, confirmed render-level noise contributor.

### Root-cause chain (ranked, per §4)

1. **Scale/opacity densification degeneracy, pre-existing upstream**: the timing-only E1b baseline already has only 2,712 / 37,265 Gaussians in view (median in-view scale 11 cm) and 11,174 off-scene floaters > 10 cm at opacity ≈ 1.0. Across the W3/W4 ladder the in-view representation monotonically degrades (2,712 → 1,318 → 987 → 1,035 → 1,528 in view; median scale 11 → 27 cm), tracking the PSNR slide (20.35 → 19.65 dB). Confirmed by the cross-run checkpoint scan (`scratch/w9_degeneracy_out.jsonl`).
2. **Component branch temporal smear**: coherent mm–cm displacements of the giant in-view needles (in-view component-only amplitude p99 = 6.24 mm, max = 15.08 mm) plus displaced behind-camera monsters turn the needles into sweeping streaks. Responsibility leaks onto invisible junk (no photometric effect, but inflates support statistics).
3. **Residual outliers fully explained by population**: the 196.68 mm max / 33.37 mm p99 combined tail lives entirely in never-contributing off-scene Gaussians (component-only p99 = 30.5 mm, max = 191.8 mm there); the in-view population maxes at 15.1 mm.

### E4 gate decision: **NO-GO**

Against the §6 conditions: (1) mechanism identified but unfixed; (2) W8 reconciliation cleared; (3) no runaway, amplitude tanh-bounded and prior-controlled, junk support bounded; (4) residual outliers explained; (5) **not cleared** — 21.97° mean phase residual and cam08 ratio 0.18 unchanged; (6) photometric cost acknowledged (19.61 vs ≈ 20.45 dB); (7) timing change unresolved; (8) all-camera inspection cleared. Minimal correction candidates for a separate, explicitly authorized single-factor rerun: off-scene opacity decay / scale cap; densification scale-growth cap; in-frustum responsibility eligibility. Pruning-as-fix remains rejected per §5.

Historical parent/creation provenance and direct-evidence membership remain unrecoverable from the historical checkpoints (explicitly preserved as unknown); cross-run matched statistics were not constructed (no ID match table).
