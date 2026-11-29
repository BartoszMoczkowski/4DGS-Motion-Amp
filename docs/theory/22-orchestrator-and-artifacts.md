---
title: Orchestrator and artifacts
tags: [4dgs, theory, orchestrator, dag, artifacts, configuration]
status: current-code
---

# Orchestrator and artifacts

## Purpose

Resolve configuration, execute pipeline stages in the correct environment, pass typed artifacts between them, and preserve reproducible run outputs. The orchestrator changes execution and bookkeeping, not the mathematical model described in the earlier notes.

**Implementation anchors:** `orchestrator/pipeline/config/`, `orchestrator/pipeline/stages/`, `orchestrator/pipeline/artifacts.py`, `orchestrator/pipeline/paths.py`.

## Layered configuration

YAML presets inherit through `extends:`. `base.yaml` supplies the `multipleview` model/training defaults; scene and experiment presets override selected fields. Pydantic models supply values not explicitly set by a preset.

Configuration is grouped by responsibility, including `model`, `hidden`, `optim`, `train`, `render`, `amp`, `seg_extract`, `segment`, `seg_eval`, ROI, and capture-related sections. CLI flags map to configuration overrides rather than constructing a separate execution path.

A `--dry-run` resolves and prints stage/configuration choices without executing them. The resolved snapshot stored with a run is more authoritative for reproducing that run than a subsequently edited preset.

## Post-conversion DAG

```mermaid
flowchart LR
    S[scene] --> T[train.default]
    T --> M[model]
    M --> R[render.default]
    M --> X[seg_extract.default]
    M --> A[amp.default]
    X --> Y[trajectories]
    Y --> G[segment.*]
    G --> P[segmentation]
    P --> E[seg_eval.default]
    GT[gt_segmentation] --> E
    Y --> RG[roi.motion_gate]
    M --> RL[roi.mask_lift]
    Y --> RO[roi.mask_oracle]
    GT --> RO
    RG --> G
    RL --> G
    RO --> G
    P --> C[render.cluster]
    M --> C
```

An ROI is optional and can gate the segmentation output. Ground truth is external to segmentation except for explicitly enabled diagnostic calibration.

## Stage contracts and environments

| Stage | Inputs → outputs | Environment |
|---|---|---|
| `train.default` | `scene` → `model` | CUDA |
| `render.default` | `model` → `renders` | CUDA |
| `amp.default` | `model` → `amp_video` | CUDA |
| `seg_extract.default` | `model` → `trajectories` | CUDA |
| `segment.rigid` | `trajectories` → `segmentation` | host CPU |
| `segment.rigid2` | `trajectories` → `segmentation` | host CPU |
| `segment.kabsch` | `trajectories` → `segmentation` | host CPU |
| `segment.multicut` | `trajectories` → `segmentation` | host CPU |
| `segment.mbs` | `trajectories` → `segmentation` | CUDA |
| `roi.motion_gate` | `trajectories` → `roi_mask` | host CPU |
| `roi.mask_lift` | `model` → `roi_mask` | CUDA |
| `roi.mask_oracle` | `trajectories`, `gt_segmentation` → `roi_mask` | host CPU |
| `seg_eval.default` | `segmentation`, `gt_segmentation` → result JSON | host CPU |
| `render.cluster` | `model`, `segmentation` → `cluster_video` | CUDA |

Optional ROI input is discovered from the run context even where it is not a hard declared input. Experiment entries can evaluate several implementations in one run and key results by implementation/entry name.

## Vendored execution model

GPU scripts are copied into `orchestrator/pipeline/vendored/cuda/` and executed in the project’s CUDA container. CPU segmentation/evaluation logic is vendored under `vendored/host/` and imported by host stages.

This avoids shelling out to reference scripts or mutating `sys.path`. Reference and vendored files should be kept synchronized deliberately:

- `core/train.py` and vendored `cuda/train.py` are currently byte-identical;
- vendored `cuda/amp.py` mirrors the current mean-anchored amplification fixes and documents its integer-factor CLI quirk;
- vendored `host/rigidity_graph.py` explicitly lists reference robustness fixes not yet ported, as noted in [[14-rigidity-graph-segmentation]].

Path host/container translation is centralized in `orchestrator/pipeline/paths.py`.

## Canonical run tree

```text
runs/<run_id>/
├── manifest.json
├── config_snapshot.json
├── logs/
├── train_out/
│   ├── point_cloud/iteration_<N>/point_cloud.ply
│   ├── point_cloud/iteration_<N>/deformation.pth
│   └── video/<video_path>                 # amplified output
├── trajectories.npz
├── segmentation_<impl>.npz
├── roi_mask.npz                           # when requested
├── seg_eval_result_<impl>.json
└── ... stage-specific diagnostics
```

The manifest joins artifacts to producing stages and stores diagnostic metadata. Run IDs identify the preset/experiment variant and a unique suffix. Legacy `output/` models require migration/wrapping before commands that expect a run manifest.

## Experiments and results

Declarative experiments expand scene variants and segmentation implementations into separate runs. Results are keyed by `(run_id, impl)` and can be rebuilt into `runs/experiment_results.csv` from manifests. Per-implementation evaluation files prevent later implementations from overwriting earlier scores.

Local MLflow tracking mirrors run metadata/metrics when available; the manifest remains the source of truth and tracking failure does not invalidate a run.

## Data-flow boundary to remember

The trained model fans out into three independent consumers:

1. ordinary rendering;
2. trajectory extraction → segmentation → evaluation/visualization;
3. FFT motion amplification.

There is no current DAG edge from segmentation to `amp.default`. Any future per-part FFT amplification would require a new artifact contract and implementation, not merely a preset change.

## Related notes

[[00-pipeline-overview]] · [[09-training-and-densification]] · [[13-trajectory-extraction]] · [[19-roi-generation]] · [[20-segmentation-evaluation]] · [[21-motion-amplification]]
