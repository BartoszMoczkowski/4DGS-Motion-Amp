# 4DGS Motion Segmentation Methods

Overview of the primary motion segmentation implementations (`segment.<impl>`) available in the codebase.

---

## 1. Primary Segmentation Implementations

### 1. `rigid` ([`segment.rigid`](file:///c:/Users/barte/Code/PythonScripts/4DGS-Motion-Amp/orchestrator/pipeline/stages/segment_rigid.py))
**Option B Baseline: Local Rigidity-Graph Clustering**
- **Type**: Pure CPU / NumPy / SciPy baseline.
- **Stage Class**: [`SegmentRigidStage`](file:///c:/Users/barte/Code/PythonScripts/4DGS-Motion-Amp/orchestrator/pipeline/stages/segment_rigid.py#L28-L88)
- **Reference Script**: [`motion-seg/motion_seg/segment_rigid.py`](file:///c:/Users/barte/Code/PythonScripts/4DGS-Motion-Amp/motion-seg/motion_seg/segment_rigid.py)
- **Algorithm**:
  - Builds a spatial $k$-NN graph ($k \approx 12$) in canonical coordinate space.
  - Computes edge rigidity as the temporal standard deviation of pairwise point distances:
    $$\sigma_{ij} = \text{std}_t\left(\|p_i(t) - p_j(t)\|\right)$$
    (equals 0 for an ideal rigid pair).
  - Uses log-space Otsu thresholding to automatically identify and sever non-rigid edges.
  - Extracts connected components and merges components smaller than `min_size` into nearest neighbor clusters.
  - Marks low-opacity floaters with label `-1`.

### 2. `rigid2` ([`segment.rigid2`](file:///c:/Users/barte/Code/PythonScripts/4DGS-Motion-Amp/orchestrator/pipeline/stages/segment_rigid2.py))
**Multiscale Rigidity Graph + Spectral Partitioning (Proposal 06)**
- **Type**: Pure CPU / NumPy / SciPy.
- **Stage Class**: [`SegmentRigid2Stage`](file:///c:/Users/barte/Code/PythonScripts/4DGS-Motion-Amp/orchestrator/pipeline/stages/segment_rigid2.py#L43-L117)
- **Reference Script**: [`motion-seg/motion_seg/rigidity_graph.py`](file:///c:/Users/barte/Code/PythonScripts/4DGS-Motion-Amp/motion-seg/motion_seg/rigidity_graph.py)
- **Algorithm**:
  - Applies temporal FFT band-pass denoising around the dominant motion drive frequency and harmonics to filter reconstruction jitter.
  - Calibrates rigidity scores into normalized $z$-scores against estimated static noise floors.
  - Supports adaptive thresholding and optional spectral partitioning across $k$ clusters.
  - Writes an edge separability diagnostic (`separability.json`) measuring AUROC against ground truth to assess signal-to-noise ratio.

### 3. `kabsch` ([`segment.kabsch`](file:///c:/Users/barte/Code/PythonScripts/4DGS-Motion-Amp/orchestrator/pipeline/stages/segment_kabsch.py))
**Iterative Kabsch Expectation-Maximization Rigid-Body Clustering (Proposal 05)**
- **Type**: Pure CPU / NumPy / SciPy.
- **Stage Class**: [`SegmentKabschStage`](file:///c:/Users/barte/Code/PythonScripts/4DGS-Motion-Amp/orchestrator/pipeline/stages/segment_kabsch.py#L34-L88)
- **Algorithm**:
  - Global Expectation-Maximization (EM) clustering fitting $K$ rigid bodies across $T$ frames simultaneously:
    - **E-step**: Computes soft assignment responsibilities $r_{ik} \propto \exp(-\|p_i(t) - (R_k(t) p_{i,0} + T_k(t))\|^2 / 2\sigma^2)$.
    - **M-step**: Solves optimal per-frame 3D rigid transformations $[R_k(t), T_k(t)]$ for each component using the weighted Kabsch algorithm.
  - Seeded via spectral clustering or FFT frequency fingerprints.
  - Supports Bayesian Information Criterion (BIC) sweeps over cluster count candidate ranges.

### 4. `multicut` ([`segment.multicut`](file:///c:/Users/barte/Code/PythonScripts/4DGS-Motion-Amp/orchestrator/pipeline/stages/segment_multicut.py))
**Multi-Channel Affinity Graph Fusion with Lifted Multicut Solver**
- **Type**: Pure CPU / Optimization.
- **Stage Class**: [`SegmentMulticutStage`](file:///c:/Users/barte/Code/PythonScripts/4DGS-Motion-Amp/orchestrator/pipeline/stages/segment_multicut.py#L69-L223)
- **Algorithm**:
  - Fuses multiple distinct feature spaces into a single signed edge affinity graph:
    1. Spatial distance in canonical 3D space.
    2. Appearance similarity (RGB extracted from spherical harmonics DC components).
    3. Trajectory motion coherence / Fourier phasors.
    4. Optional 2D multi-view semantic mask consistency.
  - Partitions edges using Correlation Clustering / Lifted Multicut via Greedy Additive Edge Contraction (GAEC) followed by Kernighan-Lin (KL) boundary refinement.

### 5. `mbs` ([`segment.mbs`](file:///c:/Users/barte/Code/PythonScripts/4DGS-Motion-Amp/orchestrator/pipeline/stages/segment_mbs.py))
**Option A: MultiBodySync Adaptation (MotNet Neural Affinity Head)**
- **Type**: GPU / CUDA container (`submodules/multibody-sync-4dgs`).
- **Stage Class**: [`SegmentMbsStage`](file:///c:/Users/barte/Code/PythonScripts/4DGS-Motion-Amp/orchestrator/pipeline/stages/segment_mbs.py#L49-L111)
- **Reference Script**: [`motion-seg/motion_seg/mbs_infer.py`](file:///c:/Users/barte/Code/PythonScripts/4DGS-Motion-Amp/motion-seg/motion_seg/mbs_infer.py)
- **Algorithm**:
  - Leverages exact analytic 4DGS flow ($p_i(t_l) - p_i(t_k)$) between time steps, bypassing MultiBodySync's correspondence search / FlowNet stages.
  - Computes pairwise motion affinities via MultiBodySync's pre-trained MotNet neural network.
  - Performs spectral motion segmentation synchronization across views on an FPS subsampled working set ($N \approx 4000$).
  - Propagates final cluster labels back to the full Gaussian point cloud using 3-NN interpolation.

---

## 2. CLI Execution

All segmentation methods can be run through the unified `amp` CLI:

```bash
# Full pipeline on a preset:
uv run amp seg run <preset_or_run_id> --impl <rigid|rigid2|kabsch|multicut|mbs>

# Individual stages on an existing run (extracts trajectories -> segments):
uv run amp seg rigid <run_id>
uv run amp seg rigid2 <run_id>
uv run amp seg kabsch <run_id>
uv run amp seg multicut <run_id>
uv run amp seg mbs <run_id>

# Evaluate clustering against ground truth:
uv run amp seg eval <run_id> [--bg-label 0|auto] [--drop-floaters]
```
