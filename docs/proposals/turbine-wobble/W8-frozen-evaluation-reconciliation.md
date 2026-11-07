# W8 (T56) — Frozen physical-time evaluation and run reconciliation

**Status:** implemented — D0 artifact reconciliation complete; W9 quantitative conclusions blocked  
**Phase:** 15 (Evidence-Gated Recovery and Redesign)  
**Depends on:** W2 (T50) and W6 (T54) implementations; existing run artifacts  
**Experiment:** D0 (frozen multi-run evaluation; no new training)  
**Gate before W9:** One versioned evaluator reproduces all legacy diagnostics that remain valid, explicitly labels superseded definitions, and reports branch-, population-, camera-, and artifact-specific results without unexplained baseline-number changes.

---

## 1. Objective

Create the measurement contract required by every subsequent rescue or redesign step. The immediate purpose is not to improve the reconstruction, but to make E1b, E2, the residual-L2 control, the unstable E3 run, and the E3 rerun comparable without mixing time bases, displacement definitions, Gaussian populations, or motion branches.

The current visual reference is `runs/turbine_r1_missing_6_w4_e3-9b471697`. It remains the **best visual motion so far**, not a physically validated baseline. Its reported 24.88 mm shared amplitude is prior-controlled and must not be used as ground truth.

## 2. Artifact and revision readiness

Before calculating metrics, record:

1. Current git revision and dirty-tree state; preserve unrelated changes.
2. Resolved configuration, run manifest, random seed, and relevant artifact SHA-256 hashes for every evaluated run.
3. Readability of checkpoints, `trajectories.npz`, `learned_offsets.json`, `motion_components_state.json`, `eval_w2.json`, and training curves where present.
4. Evaluator source revision and a version identifier for the evaluation schema.
5. The Gaussian population represented by every trajectory artifact, including stable IDs and parent/creation provenance where available.

Evaluate the following as distinct experimental conditions:

| Label | Run identification | Required interpretation |
|---|---|---|
| E1b | Resolve the exact run ID from preserved artifacts | Timing-only baseline; approximately 20.45 dB in the earlier consistent comparison |
| E2 | Resolve the exact run ID from preserved artifacts | Soft-weighting diagnostic; target-band response improved, but physical recovery was not established |
| E2-residual-L2 | `turbine_r1_missing_6_w3_e2_residual_l2-10e6ad8b` | Regularizer-only control; component stayed near initialization and improvements belong to global residual L2 shrinkage |
| E3-active-unstable | `turbine_r1_missing_6_w4_e3_active_unstable-625cdb58` | Engaged but gauge-unstable component run; not a valid stable W4 baseline |
| E3-rerun | `turbine_r1_missing_6_w4_e3-9b471697` | Best visual motion so far; runaway controlled, but noise, residual outliers, photometric cost, and physical disagreement remain |

Missing or ambiguous artifacts produce `INCONCLUSIVE`, never silent substitution with another run.

## 3. Frozen metric definitions

Every output record must explicitly identify all of the following:

1. **Time base:** physical seconds are authoritative. If normalized time $t_n\in[0,1)$ is used internally, document and test $t_{\mathrm{sec}}=t_nT_{\mathrm{duration}}$.
2. **Duration convention:** distinguish $N/f_s\approx13.047374$ s duration from the $(N-1)/f_s\approx12.997384$ s first-to-last sample span.
3. **Motion quantity:** maximum trajectory excursion, total displacement percentile, and harmonic amplitude at $f_0=5.690745$ Hz are different metrics.
4. **Reference position:** displacement from canonical position is distinct from displacement about the temporal mean.
5. **Motion branch:** report canonical/static, HexPlane-only, component-only, and combined deformation separately.
6. **Population:** distinguish the full population, diagnostic opacity/visibility-filtered populations, and explicit matched Gaussian identities across runs.
7. **Spectrum:** distinguish target-band power/amplitude from total spectral power and off-band energy.
8. **Provenance:** attach run ID, git revision, resolved config, evaluator version, and artifact hashes.

A historical evaluation at 5.69 normalized cycles over the sequence corresponds to approximately 0.436 Hz physical, not 5.690745 Hz. Preserve such outputs as legacy diagnostics with an explicit time-base label; do not silently rewrite or compare them with physical-time results.

## 4. Evaluation protocol

### 4.1 Optical and harmonic evaluation

Use identical real/render patch definitions, tracking implementation, physical timestamps, and rejection criteria. For every patch and camera, report:

- real and rendered complex harmonic coefficients $Z=Ae^{i\phi}$;
- amplitude ratio $A_{\mathrm{render}}/A_{\mathrm{real}}$;
- wrapped absolute phase residual and equivalent time shift;
- complex vector error $|Z_{\mathrm{render}}-Z_{\mathrm{real}}|/|Z_{\mathrm{real}}|$;
- real-track $R^2$, visibility, temporal coverage, and sample count;
- explicit acceptance, rejection, or `INCONCLUSIVE` reason.

Retain per-view distributions. Do not replace absolute phase residuals with a signed circular mean, and do not let a favorable mean amplitude ratio conceal cam08-scale failures.

### 4.2 Three-dimensional trajectory evaluation

For a frozen population, export matched residual-only, component-only, and combined trajectories. Report percentiles only within a declared population and branch. Attach stable ID, parent, creation iteration, canonical position, opacity, scale, visibility, responsibilities, and camera projections to suspect trajectories.

Diagnostic filters may localize artifacts, but final reports must also include the unfiltered scene. Children created by densification are reported separately from the frozen parent population.

### 4.3 Visual and photometric evaluation

- Render diagnostic videos at **20.004025 fps**, never infer physical timing from MP4 metadata.
- Use identical cameras and physical timestamps for canonical and branch renders.
- Report held-out PSNR/SSIM together with physical metrics; a better-looking video alone cannot pass.
- Preserve static regions and high-displacement points in all-camera visual inspection.

## 5. Gate policy

Keep the existing $R^2\geq0.50$ track-quality requirement and the historical approximately ±30% amplitude-fidelity target when reconciling earlier experiments. Do not lower these thresholds after inspecting results.

The stricter research-proposed real-data criteria—amplitude ratio 0.80–1.25 and absolute phase residual $\leq10^\circ$ across at least three independent rigid patches in at least three views—may be adopted only as a clearly versioned, preregistered protocol. Forward-code invariants may use exact numerical tolerances; physical gates must include support and uncertainty and must permit `INCONCLUSIVE` when reference evidence is inadequate.

## 6. Implementation points and tests

Inspect current implementations rather than assuming historical line numbers:

- `scripts/eval_multiview_wobble.py`
- `scripts/track_wobble_phase.py`
- `scripts/generate_3way_comparison.py`
- `core/scene/deformation_dispatch.py`
- `core/render.py` and `orchestrator/pipeline/vendored/cuda/render.py`
- run manifests and trajectory/export utilities

Required tests:

1. Physical-time conversion rejects the legacy normalized-frequency interpretation.
2. Excursion, canonical displacement, mean-anchored displacement, and harmonic amplitude remain separate schema fields.
3. Branch and population labels are mandatory; incompatible comparisons fail loudly.
4. Synthetic known phasors are recovered at actual nonuniform camera timestamps.
5. Low-$R^2$, low-amplitude, divergent, or missing tracks cannot produce a pass.
6. Identical artifacts and evaluator versions reproduce byte-stable numerical summaries, apart from explicitly nondeterministic metadata.

## 7. Deliverables and stop conditions

**Deliverables:**

- artifact-readiness and revision record;
- versioned evaluation-definition table and schema;
- frozen D0 evaluation of all available baseline runs;
- reconciled legacy-versus-current metric report;
- reusable evaluation outputs for W9–W16.

**Stop conditions:** unresolved artifact substitution, ambiguous physical time, missing branch/population identity, or an unexplained change in a previously reported baseline number blocks W9 quantitative conclusions and all retraining decisions.
