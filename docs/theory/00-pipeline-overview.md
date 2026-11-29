---
title: Pipeline overview
tags: [4dgs, theory, pipeline, obsidian]
status: current-code
---

# Pipeline overview

> [!info] Scope
> This note set describes the pipeline **as implemented now**, beginning with an already converted scene. COLMAP, USD authoring, Isaac Sim capture, and capture conversion are intentionally outside the theoretical scope. Implementation references point to the code that defines the behavior; historical proposals are not treated as evidence of active behavior.

## End-to-end data flow

```mermaid
flowchart TD
    A[Converted MultipleView scene] --> B[Canonical Gaussian initialization]
    B --> C[Coarse static training]
    C --> D[Fine spacetime training]
    H[HexPlane field] --> D
    M[Deformation MLP] --> D
    F[Optional Fourier rigid head] --> D
    S[Optional soft motion components] --> D
    D --> E[Trained model: PLY + deformation.pth]
    E --> R[Standard rendering]
    E --> X[Trajectory extraction]
    X --> G{Segmentation implementation}
    G --> G1[rigid]
    G --> G2[rigid2]
    G --> G3[kabsch]
    G --> G4[multicut]
    G --> G5[mbs]
    G1 --> V[Evaluation and cluster visualization]
    G2 --> V
    G3 --> V
    G4 --> V
    G5 --> V
    E --> P[FFT parameter-channel amplification]
    P --> O[Amplified video]
```

The common representation is a set of canonical 3D Gaussians. A time-dependent deformation maps them to each requested timestamp; differentiable rasterization turns the deformed set into images. Training optimizes both the Gaussian parameters and the deformation model. All later motion analysis starts from that same trained deformation path.

## Base configuration versus concurrent variants

“Base” below means the resolved `multipleview` configuration inherited from `orchestrator/pipeline/config/presets/base.yaml`. Scene and experiment presets can override it.

| Component | Base behavior | Currently implemented alternatives |
|---|---|---|
| Deformation | Six-plane HexPlane + residual decoder | `no_grid`; optional `empty_voxel` or `static_mlp` masks |
| Training stages | 3,000 coarse + 15,000 fine iterations | gated coarse deformation; presets may change iteration counts |
| Structured motion | None | legacy ROI Fourier head; soft Fourier or Chebyshev components |
| Component count | Not active | fixed $K$; reversible split hypotheses; merge API exists but is not scheduled |
| Camera timing | Frame index / frame count, with sidecar offsets enabled when found | guarded learnable residual offsets |
| Segmentation | Preset-selected; `rigid` is Option B baseline | `rigid2`, `kabsch`, `multicut`, `mbs` |
| ROI production | No ROI required by baseline | `motion_gate`, `mask_lift`, `mask_oracle` |
| Amplification | Mean-anchored Eulerian displacement filtering | `eulerian`, `eulerian_abs`, `eulerian_mod`, `eulerian_abs_mod` |
| Amplification memory | Full tensor | 1,024-Gaussian chunks and/or low-VRAM transfers |

## Important dependency boundary

> [!warning] Current FFT amplification is not segmentation-driven
> Neither `core/render_amp.py` nor `orchestrator/pipeline/vendored/cuda/amp.py` reads segmentation labels. The `amp.default` stage consumes only the trained model. Its eight amplification factors select **Gaussian parameter channels**, not motion parts. The names `*_mod` mean chunked processing, not segmentation masks.
>
> Segmentation currently feeds evaluation and cluster coloring. Separately, [[05-deformation-dispatch]] exposes `component_gain`, which scales structured soft-component motion; that is a different selective-amplification primitive and is not exposed by the current `render_amp.py` CLI.

## Resolved base model at a glance

- HexPlane output dimension: $16$ per scale, scales $[1,2]$, hence $32$ concatenated features.
- Plane resolution: $[64,64,64,150]$; only spatial resolutions are multiplied by the scale factor.
- Decoder: effectively a $32\to128$ linear layer followed by independent residual heads.
- Active residual heads: position, scale, rotation, opacity, and spherical harmonics.
- Gaussian appearance: degree-3 SH, i.e. $16$ coefficients per RGB channel.
- Densification: until fine iteration 10,000; point cap and opacity/size pruning remain active.
- `pump01` additionally sets `opacity_reset_interval: 60000` to avoid an opacity reset exactly when fine deformation begins.

## Reading map

### Representation and training

1. [[01-scene-inputs-and-time]] — converted files, camera models, timestamps, masks, and offsets.
2. [[02-gaussian-representation]] — canonical parameters, activations, covariance, SH, and initialization.
3. [[03-hexplane-field]] — six-plane spacetime factorization.
4. [[04-deformation-network]] — residual decoder and its alternative paths.
5. [[05-deformation-dispatch]] — shared stage/branch selection across training and inference.
6. [[06-fourier-rigid-head]] — opt-in ROI-bound periodic rigid transform.
7. [[07-soft-motion-components]] — soft responsibilities and shared Fourier/Chebyshev motion.
8. [[08-component-split-merge]] — reversible structural hypotheses.
9. [[09-training-and-densification]] — optimization loop and adaptive Gaussian population.
10. [[10-losses-and-regularization]] — image loss, grid regularizers, schedules, and structured-motion priors.
11. [[11-roi-and-supervision]] — motion-mask weighting, trajectory reprojection, and training ROIs.
12. [[12-rendering-and-rasterization]] — projection, SH color, alpha compositing, and depth.

### Motion analysis

13. [[13-trajectory-extraction]] — dense per-Gaussian time series.
14. [[14-rigidity-graph-segmentation]] — `rigid`.
15. [[15-rigid2-spectral-segmentation]] — `rigid2` components and spectral partitions.
16. [[16-kabsch-em-segmentation]] — soft EM over full rigid trajectories.
17. [[17-multicut-segmentation]] — multichannel correlation clustering.
18. [[18-multibodysync-segmentation]] — pretrained MultiBodySync/MotNet inference.
19. [[19-roi-generation]] — motion, lifted-mask, and oracle ROIs.
20. [[20-segmentation-evaluation]] — alignment, ARI/IoU/F1, diagnostics, and coloring.

### Output and execution

21. [[21-motion-amplification]] — temporal filtering of pre-rasterization parameters.
22. [[22-orchestrator-and-artifacts]] — presets, DAG stages, environments, and run outputs.

## Source-of-truth conventions

- Orchestrated GPU stages execute vendored copies under `orchestrator/pipeline/vendored/cuda/`; host algorithms use `orchestrator/pipeline/vendored/host/`.
- `core/train.py` and its vendored CUDA copy are currently byte-identical.
- Configuration is resolved through layered YAML presets, not inferred from a historical shell script.
- “Diagnostic” means an implemented ablation or analysis path, not necessarily a default experiment.
- Equations use $N$ Gaussians, $T$ time samples, $K$ motion bodies/components, and $E$ graph edges unless stated otherwise.
