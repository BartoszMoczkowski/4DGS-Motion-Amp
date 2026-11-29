# 14 — Optimization and GPU-usage walkthrough

**Date:** 2026-11-21  
**Scope:** training/runtime optimization performed during the isolated HexPlane/deformation investigation  
**Production impact:** none; implementation and experiments remained under `hex_deform_eval/`

## 1. Executive summary

The training slowdown was not caused by GPU thermals, a competing GPU workload, or insufficient host memory. The evidence instead showed a combination of:

1. growing Gaussian rasterization work as splats became larger and more opaque;
2. increasing CUDA allocator reservation/fragmentation during long-running processes;
3. eventual pressure against the 24 GB dedicated-VRAM limit, making shared-memory spill a credible secondary penalty;
4. five-exposure rendering and gradient checkpointing multiplying forward/backward work.

Two changes produced the useful improvement:

- `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` reduced allocator overhead substantially.
- Instantaneous +5 ms training, while retaining exact five-sample exposure evaluation, reduced diagnostic training cost further. This approximation was supported by an earlier sweep showing that exposure integration did not change any camera's preferred motion amplitude.

The final matched benchmark reached **0.146 s/iteration**, compared with **1.88 s/iteration** for the original 100-step exposure baseline: a **12.9× speedup**. A subsequent real training resume sustained **0.1457 s/iteration** over 5,900 iterations and completed without the earlier multi-second slowdown.

## 2. Memory and performance terminology

The measurements are not interchangeable:

- **Allocated memory** is memory currently requested by live PyTorch tensors.
- **Reserved memory** is memory held by PyTorch's CUDA allocator, including cached blocks that are not currently live.
- **`nvidia-smi memory.used`** is device-level usage and can include allocator caches and other workloads.
- **Windows DedicatedUsage/SharedUsage** are adapter-level WDDM performance counters. Shared usage is system-memory-backed GPU memory, but adapter totals include other processes and cannot automatically be attributed to the Docker training process.
- **GPU utilization** measures active time, not throughput. A GPU can report 100% while doing many small or serialized operations with low memory bandwidth and low power.

This distinction mattered because high GPU utilization initially looked like healthy compute while iteration latency was increasing.

## 3. Initial symptoms

Several known-motion training runs started with acceptable throughput and then slowed progressively. At the worst points:

- iterations took multiple seconds rather than fractions of a second;
- `nvidia-smi` reported approximately **24.26 GiB** used on a **24 GiB** RTX 3090;
- the long-running process therefore had little dedicated-memory headroom and could plausibly spill into shared memory;
- the slowdown persisted across resumed runs and was worse during exposure-integrated training.

Training was paused at complete checkpoints rather than allowed to continue indefinitely. Checkpoints preserved the model, optimizer state, and history, allowing the same states to be resumed for controlled benchmarking.

## 4. Hardware and system checks

A representative slow-state measurement showed:

| Measurement | Observed value | Interpretation |
|---|---:|---|
| GPU temperature | 57°C | Not thermal throttling |
| SM clock | 1935 MHz | Normal clock |
| Memory clock | 9501 MHz | Normal clock |
| Power draw | 189.53 W | Low relative to the GPU's capability |
| GPU utilization | 100% | Active, but not necessarily efficient |
| Memory-controller utilization | 1% | Not bandwidth saturated |
| Throttle flags | `0x0` | No active NVIDIA throttle reason |
| Power state | P2 | Normal compute state |
| Container CPU | Approximately 100% | Roughly one saturated CPU core |
| Container RAM | 1.335 GiB / 19.53 GiB | Not container-memory limited |
| Host CPU load | 33% | Host not CPU saturated |
| Host free RAM | Approximately 6.5 GiB | Some host memory remained |
| Windows power plan | Balanced | Possible secondary factor, not a sufficient explanation |

No competing GPU compute process was found. The container's Python process accounted for approximately 120% CPU in the container's own accounting, while overall host CPU remained moderate.

**Conclusion:** thermal throttling, GPU contention, and simple host-resource exhaustion were rejected. Low power and memory-controller utilization alongside 100% GPU activity pointed toward launch overhead, serialized rasterization work, or allocator overhead.

## 5. Gaussian workload growth

The canonical identity audit showed that the model's rendering population changed during optimization even when the number of Gaussians stayed fixed.

Preserved known-motion checkpoints showed:

- scale p99 increased from approximately **1.11 to 1.92** scene units;
- the fraction with opacity above 0.5 increased from **9.1% to 16.7%**;
- extreme scale outliers reached approximately **145 scene units** in the corrected checkpoint;
- housing footprint p50 was approximately **8.7 px**, with p99 around **99–102 px**;
- static footprint p99 reached approximately **267–290 px**.

Larger and more opaque Gaussians cover more screen tiles. This increases alpha-blending and atomic-contribution work even when the point count is unchanged. It also explains why model optimization can increase both rendering time and memory reservations.

This is a real workload contributor, but it was not by itself a complete explanation: resuming the exact same checkpoint in a fresh process was immediately much faster and used much less reserved memory.

## 6. Fresh-process evidence

All controlled speed benchmarks resumed the frozen-housing checkpoint at iteration **4,000**, preserving model state, data, seed, corrected +5 ms timing, and housing constraints.

The original exposure path produced:

- 20-step average: **0.539 s/iteration**, **3.05 GiB** reserved;
- 100-step average: **1.880 s/iteration**, **4.07 GiB** reserved.

This demonstrated growing allocator reservation and worsening throughput within a fresh process. Peak allocated memory was only about **1.20 GiB**, substantially below reserved memory, indicating allocator/cache overhead rather than live tensor requirements alone.

A fresh resume was also much faster than the old long-running process at the same model checkpoint. Restarting therefore reset a harmful runtime memory state. The evidence supports allocator reservation growth/fragmentation; no specific Python object leak was identified.

## 7. Windows shared-memory measurements

During a 100-step exposure benchmark, Windows reported adapter-level values of approximately:

- DedicatedUsage: **8.84 GB** (about 8.23 GiB);
- SharedUsage: **358 MB** (about 342 MiB).

At the same sample, `nvidia-smi` reported **4,466 MiB** device memory, 67% GPU utilization, and 335.60 W power draw.

These counters include other processes and are not a clean per-Docker-process measurement. They show that some shared GPU memory was in use, but not that the training process itself was spilling a particular amount. The strongest shared-VRAM evidence remains the earlier long process approaching the 24 GB dedicated limit.

**Shared-memory spill was therefore treated as a credible secondary bottleneck, not as the sole root cause.** The primary fix was to prevent pathological allocator growth before that limit was reached.

## 8. Controlled optimization benchmarks

| Configuration | Steps | Seconds/iteration | Peak allocated | Peak reserved |
|---|---:|---:|---:|---:|
| Original five-exposure checkpointed path | 20 | 0.539 | 1.32 GiB | 3.05 GiB |
| Original five-exposure checkpointed path | 100 | 1.880 | 1.20 GiB | 4.07 GiB |
| Five exposures, cache clear every 20 | 100 | 1.899 | 1.20 GiB | 3.24 GiB |
| Five exposures, expandable segments | 100 | **1.145** | 1.20 GiB | **1.29 GiB** |
| Five exposures, no gradient checkpointing | 20 | 0.494 | 3.59 GiB | **11.94 GiB** |
| Instantaneous +5 ms training | 20 | 0.177 | 1.15 GiB | 2.52 GiB |
| Instantaneous +5 ms, expandable segments | 100 | **0.146** | 1.12 GiB | 1.49 GiB |

### 8.1 Expandable memory segments

Setting:

```bash
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
```

reduced exact-exposure training time by **39%** and peak reserved VRAM by **68%**. Reserved memory became nearly equal to allocated memory. This was the clearest allocator-specific improvement and did not change model behavior.

### 8.2 Periodic cache clearing

Calling `torch.cuda.empty_cache()` periodically reduced reserved memory from 4.07 to 3.24 GiB but did not improve speed: 1.899 versus 1.880 s/iteration. It is safe at checkpoint boundaries, but is not a performance solution.

### 8.3 Disabling gradient checkpointing

Removing exposure gradient checkpointing saved only a small amount of time in the 20-step comparison, while reserved VRAM increased from 3.05 to 11.94 GiB. This is a poor trade and would increase shared-memory risk on long runs. Checkpointing was kept enabled for exact-exposure training.

### 8.4 Incremental exposure accumulation

The original implementation stacked five full-resolution images before summing them. Incremental accumulation removed that extra stacked allocation. A short benchmark showed lower reserved memory but slightly slower execution, so it was retained as spill resistance rather than presented as a speed optimization.

### 8.5 Instantaneous diagnostic training

The exact exposure sweep had already shown no change in any camera's amplitude ranking. This made instantaneous +5 ms training a reasonable diagnostic approximation, with exact five-sample exposure integration retained for final evaluation.

Combining instantaneous training with expandable segments produced the largest improvement: **0.146 s/iteration**, a **12.9× speedup** over the original 100-step exposure baseline.

This is an observation-model approximation during training, not an exact replacement for all future experiments. Strict confirmation can still use exact-exposure training with expandable segments.

## 9. Implementation locations

All runtime work stayed isolated:

- `hex_deform_eval/known_motion_oracle.py`
  - five-sample exposure rendering;
  - optional instantaneous training;
  - exposure gradient checkpointing;
  - incremental exposure accumulation;
  - optional cache clearing;
  - resumable model/optimizer checkpoints;
  - frozen-housing and geometry-anchor controls used by the experiments.
- `hex_deform_eval/benchmark_training.py`
  - matched short resumes from a specified checkpoint;
  - elapsed-time, peak-allocated, and peak-reserved measurements.
- `hex_deform_eval/amplitude_sweep.py`
  - instantaneous, exposure-integrated, and corrected-time amplitude sweeps supporting the diagnostic training approximation.
- `hex_deform_eval/runs/speed_*/result.json`
  - raw benchmark outputs.

Docker commands used `MSYS_NO_PATHCONV=1` where necessary to prevent Git Bash from rewriting absolute `/workspace/...` paths into host-style paths. This was an execution-correctness fix, not a GPU optimization.

No production `core/` or orchestrator training files were modified.

## 10. Sustained real-training validation

The frozen-housing experiment resumed from checkpoint 4,000 with expandable segments and instantaneous training.

At the requested 15-minute check:

- current iteration: **9,900 / 12,000**;
- new iterations since resume: **5,900**;
- elapsed training time: **859.50 s**;
- average throughput: **0.1457 s/iteration**;
- sampled device memory: approximately **3.1 GiB**;
- no recurrence of the previous multi-second slowdown.

The remaining training then completed:

- resumed training time to iteration 12,000: **1,160.48 s**, or **19.34 minutes**;
- total background wall time including final evaluation: approximately **21.6 minutes**.

This confirms that the benchmark improvement survived a real multi-thousand-iteration training run. It was not only a short-startup effect.

## 11. Effect on the scientific experiment

The optimized frozen-housing model reached 12,000 iterations and was evaluated with exact exposure integration. Freezing housing geometry made full-GT motion nearly neutral rather than strongly penalized, but reconstruction quality was lower than the free-canonical model.

A later soft-anchored fine-tune improved PSNR and reduced canonical drift but did not solve motion recovery. Those outcomes are documented separately in:

- `12-frozen-housing-result.md`;
- `13-soft-anchor-result.md`.

The performance work did not change the scientific verdict: HexPlane capacity, camera conversion, and exposure integration were not the binding problems; photometric motion identifiability remained unresolved.

## 12. Recommended operational recipe

For isolated diagnostic training:

```bash
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export MSYS_NO_PATHCONV=1
```

Prefer instantaneous +5 ms training with exact-exposure evaluation when the goal is fast diagnosis. Use exact-exposure training with expandable segments when strict image-formation fidelity is required.

Keep exposure gradient checkpointing enabled. Use checkpoints for recoverability and optional cache clearing, not as a claim of faster execution. Continue to monitor:

- actual iterations per second over hundreds of steps;
- allocated and reserved PyTorch memory;
- `nvidia-smi` device memory;
- Windows dedicated/shared counters with the attribution caveat;
- Gaussian scale and opacity distributions.

Do not judge performance from GPU utilization alone.

## 13. Verification and current status

- Isolated tests: **16 passed** after the runtime and experiment changes.
- Existing production suite: **657 passed, 9 skipped** earlier in the investigation; production files were not changed by this runtime work.
- Benchmark outputs and real-training history were preserved under `hex_deform_eval/runs/`.

At the time of writing, the harness had reported the paired C0/C1 trajectory-supervision task as `lost`, but inspection showed the Docker process was still running. C0 had completed and C1 had reached a checkpoint at iteration 1,500. No C1 result is claimed here, and the running process was left untouched.
