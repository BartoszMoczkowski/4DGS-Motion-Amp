# 02 — Direct deformation oracle

**Status:** complete — HexPlane passes; MLP-only control fails across seed/budget checks

## Purpose

Determine whether the native deformation network can express and optimize the known signal without rendering, photometric ambiguity, canonical Gaussian optimization, densification, or temporal regularization.

## Method

Use fixed canonical coordinates and GT housing membership. At every actual camera timestamp, supervise the predicted position against

```text
p_i(t) = p_i_canonical + A * axis * sin(2*pi*f0*t + phase).
```

All housing points share the exact rigid translation. Static points provide zero-displacement controls. Position error is the only loss.

Paired variants:

1. stock HexPlane grid and decoder (`64,64,64,150`, multiresolution `[1,2]`, width 128, depth 0);
2. MLP-only control (`no_grid=True`) with the same decoder heads;
3. full-clip versus short-clip normalized-time conventions if the short-clip fit passes.

Use the same points, timestamps, initialization seed, and optimization budget within each pair. Save predictions and metrics throughout optimization, not only at the final step.

## Attribution

- HexPlane failure plus MLP-only success implicates the grid/encoder/time parameterization.
- Failure of both variants implicates the shared decoder, optimization, scaling, or implementation.
- HexPlane success establishes expressivity and shifts attention to photometric discovery, initialization, loss, regularization, or canonical geometry.

A direct-fit failure is not called a capacity limit until repeated with another seed and a longer budget.

## Results

All fits used 30,001 GT housing points plus 3,000 static controls and actual nonuniform camera timestamps.

| Variant | Seed / iterations | Amplitude ratio | Abs. phase error | Waveform NRMSE | Verdict |
|---|---:|---:|---:|---:|---|
| HexPlane, short normalization | 0 / 6,000 | 0.9976 | 0.0018° | 0.0098 | PASS |
| HexPlane, full-clip normalization | 0 / 6,000 | 0.9950 | 1.372° | 0.1081 | near-pass; NRMSE slightly above 0.10 screen |
| MLP-only, short normalization | 0 / 6,000 | 0.0265 | 17.73° | 0.9926 | FAIL |
| MLP-only, short normalization | 1 / 6,000 | 0.0079 | 141.93° | 1.0092 | FAIL |
| MLP-only, short normalization | 0 / 20,000 | 0.0095 | 9.27° | 0.9928 | FAIL |

Artifacts: `hex_deform_eval/runs/direct_*/result.json` and `trajectories.npz`.

The full HexPlane network can fit the known trajectory almost exactly. HexPlane/grid capacity is therefore **not** the binding constraint in this perfect synthetic case. The raw-time MLP-only path does not discover the oscillation under matched or extended optimization, which emphasizes the useful temporal representation supplied by HexPlane rather than identifying HexPlane as the culprit.

The stock `no_grid=True` branch could not be used as written: `Deformation.query_time` assigns a local `h` but then evaluates an undefined `hidden` variable. The MLP-only control above uses an isolated subclass implementing the intended raw position-plus-time query. This is an implementation defect in the optional no-grid branch, not a failed capacity measurement and not a change to production code.
