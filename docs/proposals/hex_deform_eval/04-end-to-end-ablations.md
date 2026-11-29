# 04 — End-to-end short-clip ablations

**Status:** E0/E1 screening complete; both fail recovery; E1-pass restoration ladder not triggered

## Fixed conditions

All runs use the 20-frame subset, fixed physical camera timestamps, and the same evaluation definitions. Optional motion components, Fourier heads, trajectory losses, learnable offsets, split/merge, and hard ROI gates remain off.

Paired runs use matched iteration budgets and checkpoints. Shortening the dataset is not a reason to reduce the optimization budget silently.

## E0 — stock short baseline

Reproduce S1b settings on the 20-frame subset. This measures the combined effect of fewer images and denser normalized-time sampling without removing any stock-training mechanism.

## E1 — controlled native recovery

Use a frozen labeled population, no static coarse stage, no densification/pruning, position-only deformation (`no_ds/no_dr/no_do/no_dshs=True`), and zero temporal regularizers. Image loss, optimizer budget, cameras, and timestamps otherwise match E0.

E1 is intentionally a permissive combined diagnostic. It cannot by itself identify which removed factor caused a failure.

## Conditional restorations

If E1 passes, restore each factor in a separate run against E1:

1. stock temporal regularizers;
2. non-position deformation channels;
3. static coarse stage;
4. densification/pruning.

The first factor that reintroduces collapse is the binding candidate and receives a paired-seed check.

If E1 fails while both oracles pass, use the direct oracle to select the smallest next test: MLP-only end-to-end when HexPlane is implicated; otherwise one normalized housing-weighted image-loss arm with gradient measurements for position/grid, canonical positions, and non-position channels.

## Results

Artifacts: `hex_deform_eval/runs/E0_stock_short20/metrics.json` and `E1_native_short20/metrics.json`.

| Run | Population | Amplitude ratio | Abs. phase error | Direction cosine | Waveform NRMSE | Static leakage | Verdict |
|---|---:|---:|---:|---:|---:|---:|---|
| E0 stock | 261,796 | 0.3662 | 28.83° | 0.9997 | 0.7034 | 0.4501 | FAIL |
| E1 controlled | 150,000 | 58.3396 | 153.34° | 0.6910 | 332.38 | 0.1990 | FAIL — unstable over-motion |

E0 improves substantially over the 164-frame S1b amplitude recovery (2.1%) but remains far below the 0.80–1.25 gate. Its direction is correct, while phase and static leakage fail. E0 therefore shows that shortening/denser normalized-time sampling helps, but does not solve recovery.

E1's removal of coarse initialization, population changes, non-position channels, and temporal regularization does not recover the signal. Instead it produces large, incoherent, incorrectly phased deformation and visibly blurred renders. The frozen population remains exactly 150,000 points, confirming the controlled population setting.

The E1-pass restoration ladder is not triggered. Because the known-motion oracle also failed, an MLP-only end-to-end or loss-weighting arm would not isolate a supported binding constraint. The next architectural target is the Gaussian photometric/observation pipeline, not HexPlane capacity.

All-camera comparison sheets at frames 1/10/20 are in `hex_deform_eval/runs/comparisons/`. They show E0 visually close to the input and E1 visibly displaced/blurred. These images are diagnostic support, not physical acceptance evidence.

These are single-seed GPU screening outcomes. Repeat the decisive arms with a paired seed before claiming a final mechanism.
