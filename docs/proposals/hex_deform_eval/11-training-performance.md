# 11 — Training-time and VRAM audit

**Status:** complete — expandable segments and instantaneous training substantially reduce cost

## Motivation

The frozen-housing run was stopped at checkpoint 4,000 because iteration time increased to several seconds and the long process approached 24 GB VRAM. Benchmarks resume that exact checkpoint with identical corrected motion, frozen housing geometry, seed, and data. Only runtime/memory settings vary.

## Benchmarks

| Configuration | Steps | Seconds/iteration | Peak reserved VRAM |
|---|---:|---:|---:|
| Five exposures, original checkpointed path | 20 | 0.539 | 3.05 GiB |
| Five exposures, original checkpointed path | 100 | 1.880 | 4.07 GiB |
| Five exposures, clear cache every 20 | 100 | 1.899 | 3.24 GiB |
| Five exposures, expandable segments | 100 | **1.145** | **1.29 GiB** |
| Five exposures, no gradient checkpointing | 20 | 0.494 | 11.94 GiB |
| Instantaneous +5 ms training | 20 | 0.177 | 2.52 GiB |
| Instantaneous +5 ms, expandable segments | 100 | **0.146** | **1.49 GiB** |

The 100-step matched comparisons show that expandable segments reduce exposure-training time by **39%** and reserved VRAM by **68%**. Instantaneous+expandable training is **12.9× faster** than the 100-step exposure baseline.

Disabling gradient checkpointing is not useful: it provides only a small speed improvement while sharply increasing VRAM. Periodic cache clearing reduces reserved memory but does not improve iteration time.

## Shared-memory interpretation

The long process approached the GPU's dedicated-memory limit, making shared-memory spill a credible secondary bottleneck. Fresh-process measurements instead showed a growing allocator reservation and degraded speed. Expandable segments keep reserved memory close to allocated memory and avoid that pathological state. Windows also showed some shared GPU usage during benchmarks, but the fresh 100-step process was not yet at the 24 GB state seen earlier.

Large opaque Gaussians and growing tile coverage remain workload contributors. Allocator fragmentation/reservation growth amplifies their cost.

## Recommended execution settings

For every subsequent isolated training process:

```bash
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
```

For the fastest diagnostic run, use **instantaneous +5 ms training with exact five-sample exposure evaluation**. This is justified by the exposure sweep, which showed no change in any camera's amplitude ranking. It is still an observation-model approximation during training, so a final strict confirmation can use exact exposure training with expandable segments.

Keep exposure gradient checkpointing enabled. Incremental exposure accumulation remains enabled to avoid the unnecessary stacked-image allocation. Cache clearing at periodic checkpoints is safe but is not a speed optimization.

The frozen-housing experiment remained stopped at checkpoint 4,000 during the benchmarks. It subsequently resumed with expandable segments and instantaneous training and completed without the previous slowdown; see `12-frozen-housing-result.md`.
