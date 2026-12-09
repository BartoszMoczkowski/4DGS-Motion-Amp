# HexPlane / deformation failure attribution

**Status:** VALIDATED AS ORACLE POSITIVE CONTROL — dense shared trajectory C4 passes full-sequence recovery gates across two seeds with GT-projected 2D observations; corrected real-observability smoke gate FAILS and real C4 remains blocked  
**Scope:** isolated 20-frame diagnostic on accepted W11 S1 v4; no production changes  
**Code and outputs:** `hex_deform_eval/`

## Why this experiment

W11 S1a/S1b recovered the known housing-motion direction (cosine similarity about 0.98/0.97) but only 5.2%/2.1% of its amplitude. Correct per-camera timestamps improved image fit but did not improve recovery. W10 separately established that imposed motion survives the shared forward, export, and amplification paths.

This does not localize the remaining failure. S1b still used a static coarse stage, temporal regularization, densification/pruning, and deformation of all Gaussian channels. A short-clip retrain by itself would retain those confounds.

The experiment therefore separates three questions:

1. Can the native HexPlane/deformation network fit the exact trajectory when supervised directly?
2. Can Gaussian splatting reconstruct the images when given the exact trajectory and stable canonical identity?
3. Which stock-training mechanism prevents end-to-end discovery if both oracles pass?

Use 20 consecutive frames, spanning approximately 0.95 s and 5.4 cycles at 5.690745 Hz. The 10-frame alternative contains only about 2.6 cycles.

## Research interpretation

The [4D-GS paper](https://openaccess.thecvf.com/content/CVPR2024/papers/Wu_4D_Gaussian_Splatting_for_Real-Time_Dynamic_Scene_Rendering_CVPR_2024_paper.pdf) optimizes dynamic rendering; it does not guarantee physically correct Gaussian trajectories. [SC-GS](https://arxiv.org/html/2312.14937) reports noisy trajectories and poor local optima for free per-Gaussian motion and improves them with compact motion bases. These results make deformation discovery and parameterization credible suspects. They do not show that the Gaussian renderer cannot represent sub-pixel rigid motion.

A stock-training collapse is therefore not sufficient evidence for a fundamental 4DGS failure. That stronger conclusion requires the known-motion representation oracle to fail even with GT-derived canonical geometry.

## Screening outcome

The direct HexPlane fit recovers 99.76% of GT amplitude with 0.0018° phase error and 0.0098 waveform NRMSE on the 20-frame clip. Full-clip normalization also recovers 99.50% amplitude, although waveform NRMSE is 0.1081. The raw-time MLP-only control fails across two seeds and a 20,000-step retry. **HexPlane is not the binding capacity bottleneck.** See `02-deformation-oracle.md` for artifacts and the isolated `no_grid` implementation defect.

The controlled known-motion 4DGS fit reaches 36.45 dB zero-motion PSNR, but full GT motion increases housing L1 by 1.142% and slightly reduces PSNR. It fails the known-motion gate: the Gaussian photometric objective does not reliably prefer the true amplitude even after canonical appearance/geometry optimization.

End-to-end E0 stock short training recovers 36.6% amplitude with correct direction but fails phase and static-leakage gates. E1 controlled training instead becomes unstable at 58× GT amplitude with incorrect phase. No E1-pass restoration arm was run.

**Current attribution:** HexPlane capacity is exonerated; the Gaussian photometric/observation pipeline is the primary failure layer. This is not yet proof that the low-level Gaussian rasterizer must be replaced. Future work should directly investigate canonical geometry, visibility, exposure/observation modeling, and motion-sensitive supervision. Decisive GPU failures remain single-seed screening results and should receive paired-seed confirmation.

## Documents

- `01-short-clip-and-metrics.md`: subset contract, physical-time handling, and acceptance gates.
- `02-deformation-oracle.md`: direct HexPlane versus MLP-only trajectory fitting.
- `03-known-motion-4dgs-oracle.md`: known-motion Gaussian representation test.
- `04-end-to-end-ablations.md`: stock and controlled training, followed by one-factor restorations.
- `05-verification-and-verdict.md`: executed checks, artifact index, and final attribution.
- `06-amplitude-sweep.md`: per-camera instantaneous known-motion amplitude/loss curves.
- `07-exposure-sweep.md`: exact five-sample 10 ms exposure-integrated amplitude/loss curves.
- `08-alignment-audit.md`: verified camera/point projection and confirmed RGB/mask timing conventions.
- `09-corrected-oracle-verdict.md`: user-selected 12,000-step corrected known-motion checkpoint result.
- `10-canonical-identity-audit.md`: canonical drift, housing ownership, and projected footprint evidence.
- `11-training-performance.md`: VRAM/shared-memory investigation and matched speed benchmarks.
- `12-frozen-housing-result.md`: fast 12,000-step frozen-housing result and free-canonical comparison.
- `13-soft-anchor-result.md`: soft geometry constraints, drift metrics, and trajectory-supervision decision.
- `14-trajectory-supervision-result.md`: C0/C1/C2 comparison and successful synthetic recovery gates.
- `15-final-validation.md`: paired-seed and full-clip results, including C2's full-sequence failure.
- `16-reprojection-full-clip-diagnosis.md`: checkpoint curve, per-camera residuals, and 15k/30k/45k budget decision.
- `17-triangulated-track-supervision.md`: measurement gate, C3 recovery result, and learning-rate correction.
- `18-shared-trajectory-optimization.md`: dense shared trajectory fit and successful cross-seed full-sequence recovery.
- `19-real-turbine-track-gate.md`: initial real-scene optical gate failure and blocked C4 execution.
- `20-real-observability-protocol-result.md`: corrected two-method observability audit, failed quality gate, and recapture decision.
- `21-filter-benchmark.md`: real, synthetic-GT, and H.265-degraded image-filter comparison; no production winner and dense-modal next direction.
- `22-filtered-loss-result.md`: end-to-end filtered-loss training, cross-seed, and camera-holdout results; no production filter adopted.
- `23-roi-background-filter-result.md`: user-reviewed ROI plus σ32 background-only blur; fewer Gaussians but no foreground reallocation and worse raw-image fit.
- `24-findings-and-next-steps.md`: post-calibration 4DGS + segmentation baseline (`24.78 dB`), spectral-spatial diagnosis, and staged segmentation-improvement roadmap (3D ROI/frequency segmentation, undistorted ROI filtering, longer training/coarse init, and HexPlane AABB focusing).
- `25-filter-retest-and-l1u-validation.md`: post-calibration DoG/Sobel auxiliary filter-loss retest on `H1_u` (rejected) and `L1_u` Step 3 second-seed (`6667`, passed) + held-out camera (`cam04`/`cam09`) validation.
- `14-gpu-optimization-walkthrough.md`: detailed slowdown, VRAM, allocator, benchmark, and sustained-runtime walkthrough.

## Decision matrix

| Direct deformation oracle | Known-motion 4DGS oracle | Learned short clip | Interpretation |
|---|---|---|---|
| HexPlane fails; MLP-only passes | Any | Any | HexPlane/grid/time parameterization is the primary suspect. |
| Both direct variants fail | Any | Any | Debug shared decoder, optimization, scaling, or implementation. |
| Direct fit passes | Fails even with GT-derived geometry | Any | Investigate 4DGS geometry, visibility, observation, or rasterizer directly. |
| Direct fit passes | Passes | E0 and E1 fail | Photometric discovery, loss balance, or gradient routing is implicated. |
| Direct fit passes | Passes | E1 passes | Restore stock factors individually to identify the binding constraint. |
| Direct fit passes | Passes | E0 passes but full clip fails | Prioritize temporal normalization/grid density and full-sequence optimization. |

Mixed or unstable results are `INCONCLUSIVE` until reproduced with a paired seed. No result in this side experiment automatically unblocks W12, real-scene E4, or amplification.

## Isolation

A self-contained subfolder is used instead of a worktree because the accepted W11 fixture, preset, capture script, and analysis are untracked, while `runs/` and CUDA submodule contents are ignored. Existing production code and prior artifacts are read-only inputs. All new code, tests, derived data, logs, and checkpoints live under `hex_deform_eval/`.
