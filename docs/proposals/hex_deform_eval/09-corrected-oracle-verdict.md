# 09 — Corrected known-motion oracle checkpoint verdict

**Status:** complete at user-selected iteration 12,000 — corrected gate FAILS

## Method

Train a fresh frozen-population known-motion oracle with both verified observation corrections:

- +5 ms physical mid-exposure timing;
- five-sample 10 ms exposure integration during training and evaluation.

The differentiable exposure path uses gradient checkpointing and passed a two-step training/backward smoke. Full training was stopped by the user because of increasing render cost. The latest complete checkpoint at **12,000 iterations** was restored without further optimization and evaluated at zero, half, and full GT motion.

Artifact: `hex_deform_eval/runs/known_motion_corrected15k_seed0/result.json`. Despite the directory name, the accepted result is explicitly the 12,000-step checkpoint.

## Results

| Motion | Housing L1 | Background L1 | Full-image PSNR |
|---|---:|---:|---:|
| Zero | 0.01019226 | 0.00496021 | 35.8477 dB |
| Half GT | 0.01014360 | 0.00495825 | 35.8742 dB |
| Full GT | 0.01029524 | 0.00496026 | 35.8299 dB |

Full GT motion increases housing error by **1.010%** relative to zero motion and slightly lowers PSNR. Half motion is again marginally better than zero. The corrected known-motion gate therefore **FAILS**.

## Interpretation

The +5 ms timing correction and exact exposure integral do not resolve the partial-amplitude preference. Camera conversion, point-cloud scale, canonical coordinates, exposure sampling, and the confirmed mid-exposure offset have now been audited. HexPlane direct fitting still passes.

The remaining evidence implicates Gaussian canonical optimization and photometric motion discovery rather than HexPlane capacity or the audited observation conversions. It still does not prove that the low-level Gaussian rasterizer must be replaced. The accepted result is a single-seed 12,000-step checkpoint, not the originally planned 15,000-step completion.
