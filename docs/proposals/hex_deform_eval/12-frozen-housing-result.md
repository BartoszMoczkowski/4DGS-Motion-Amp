# 12 — Frozen-housing corrected oracle result

**Status:** complete at 12,000 iterations with fast runtime settings — near-neutral motion response, but poor image fit

## Runtime result

The stopped 4,000-step run resumed with expandable memory segments and instantaneous +5 ms training. Exact five-sample exposure integration was retained for evaluation.

At the 15-minute check it had reached iteration 9,900: 5,900 new iterations in 859.50 s, or **0.1457 s/iteration**. Training completed all 12,000 iterations in 1,160.48 s of resumed training time (**19.34 minutes**), and evaluation finished shortly afterward. VRAM at the check was approximately **3.1 GiB**. The previous multi-second slowdown did not recur.

## Photometric result

Artifact: `hex_deform_eval/runs/known_motion_frozen_housing12k_seed0/result.json`.

| Motion | Housing L1 | Background L1 | Full-image PSNR |
|---|---:|---:|---:|
| Zero | 0.02935189 | 0.00642363 | 30.3428 dB |
| Half GT | 0.02934859 | 0.00642324 | 30.3441 dB |
| Full GT | 0.02936283 | 0.00642322 | 30.3434 dB |

Full GT changes housing error by only **+0.0373%**, compared with **+1.010%** for the free-canonical corrected checkpoint. Freezing housing geometry therefore removes almost all of the systematic full-GT penalty. Half GT remains very slightly better than zero.

However, housing L1 is about **2.9×** the free-canonical value and PSNR is approximately **5.5 dB lower**. The strict known-motion gate still fails: full GT does not reduce housing error, and the frozen model's reconstruction quality is not comparable to the free-canonical fit.

## Interpretation

Housing geometric freedom is a significant contributor to the partial-amplitude preference, but simply freezing it at the sampled GT initialization does not provide sufficient appearance reconstruction. A workable next model needs geometry/scale regularization or staged constrained updates rather than unrestricted canonical drift or a hard permanent freeze. These observations do not justify more HexPlane capacity changes or more timing/exposure ablations.
