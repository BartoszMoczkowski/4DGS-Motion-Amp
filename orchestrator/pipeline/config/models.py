"""Pydantic models for the unified pipeline config.

One typed schema covering every stage's settings, replacing three scattered sources:
``omniverse-pipeline/omniverse_pipeline/capture_config_pump.yaml``, ``core/arguments/multipleview/<name>.py``, and the
CLI flags baked into ``omniverse-pipeline/train_pump.sh`` / ``motion-seg/motion_seg/run.sh`` / ``core/render_amp.py``. See
``pipeline/config/MIGRATION.md`` for the exact old-setting -> new-field mapping and
``planning/tasks/T02-config-schema-and-presets.md`` for scope.

Design notes:
- Every model forbids unknown fields (``extra="forbid"``) so a typo or stale key fails fast at
  validation time instead of being silently ignored.
- Field names intentionally mirror the original CLI flag / dict key names (including the
  inconsistent casing already in the codebase, e.g. ``convert_SHs_python``) so migrating a
  legacy setting is a rename-free copy — see MIGRATION.md rather than "cleaning up" names here.
- This module only *describes* settings; it does not execute anything (T04+) and does not know
  about artifact paths / run directories (T03) beyond the same defaults the old scripts had.
"""

from __future__ import annotations

from typing import Literal, Optional

from pydantic import BaseModel, ConfigDict, Field, model_validator


class StrictModel(BaseModel):
    """Base for every config model: unknown fields are a hard error, not silently dropped."""

    model_config = ConfigDict(extra="forbid", validate_assignment=True)


# --- 4DGS core param groups (arguments/__init__.py: ModelParams/PipelineParams/
#     ModelHiddenParams/OptimizationParams) --------------------------------------------------


class KPlanesConfig(StrictModel):
    """``ModelHiddenParams.kplanes_config`` — not CLI-settable upstream (dict-typed), config-only."""

    grid_dimensions: int = 2
    input_coordinate_dim: int = 4
    output_coordinate_dim: int = 32
    # last entry is the TIME resolution of the deformation grid.
    resolution: list[int] = Field(default_factory=lambda: [64, 64, 64, 25])


class ModelHiddenParams(StrictModel):
    """Deformation-network hyperparameters (``arguments/__init__.py: ModelHiddenParams``)."""

    net_width: int = 64
    timebase_pe: int = 4
    defor_depth: int = 1
    posebase_pe: int = 10
    scale_rotation_pe: int = 2
    opacity_pe: int = 2
    timenet_width: int = 64
    timenet_output: int = 32
    bounds: float = 1.6
    plane_tv_weight: float = 0.0001
    time_smoothness_weight: float = 0.01
    l1_time_planes: float = 0.0001
    regularizer_anneal_iter: int = 0
    regularizer_anneal_type: str = "step"
    regularizer_anneal_end_iter: int = 0
    time_smoothness_weight_final: Optional[float] = None
    l1_time_planes_final: Optional[float] = None
    plane_tv_weight_final: Optional[float] = None

    kplanes_config: KPlanesConfig = Field(default_factory=KPlanesConfig)
    multires: list[int] = Field(default_factory=lambda: [1, 2, 4, 8])
    no_dx: bool = False
    no_grid: bool = False
    no_ds: bool = False
    no_dr: bool = False
    no_do: bool = True
    no_dshs: bool = True
    empty_voxel: bool = False
    grid_pe: int = 0
    static_mlp: bool = False
    apply_rotation: bool = False
    render_process: bool = False


class OptimizationParams(StrictModel):
    """Training-only hyperparameters (``arguments/__init__.py: OptimizationParams``)."""

    dataloader: bool = False
    zerostamp_init: bool = False
    custom_sampler: Optional[str] = None
    iterations: int = 30_000
    coarse_iterations: int = 3000
    position_lr_init: float = 0.00016
    position_lr_final: float = 0.0000016
    position_lr_delay_mult: float = 0.01
    position_lr_max_steps: int = 20_000
    deformation_lr_init: float = 0.00016
    deformation_lr_final: float = 0.000016
    deformation_lr_delay_mult: float = 0.01
    grid_lr_init: float = 0.0016
    grid_lr_final: float = 0.00016
    feature_lr: float = 0.0025
    opacity_lr: float = 0.05
    scaling_lr: float = 0.005
    rotation_lr: float = 0.001
    percent_dense: float = 0.01
    lambda_dssim: float = 0
    lambda_lpips: float = 0
    filter_loss_arm: str = ""
    lambda_filter: float = 0.0
    filter_loss_fine_only: bool = True
    weight_constraint_init: float = 1
    weight_constraint_after: float = 0.2
    weight_decay_iteration: int = 5000
    opacity_reset_interval: int = 3000
    densification_interval: int = 100
    densify_from_iter: int = 500
    densify_until_iter: int = 15_000
    densify_grad_threshold_coarse: float = 0.0002
    densify_grad_threshold_fine_init: float = 0.0002
    densify_grad_threshold_after: float = 0.0002
    pruning_from_iter: int = 500
    pruning_interval: int = 100
    prune_min_points: int = 0
    prune_big_points_after_iter: int = -1
    max_points: int = 360_000
    opacity_threshold_coarse: float = 0.005
    opacity_threshold_fine_init: float = 0.005
    opacity_threshold_fine_after: float = 0.005
    batch_size: int = 1
    add_point: bool = False
    use_motion_mask: bool = False
    motion_mask_dir: str = ""
    motion_mask_max: float = 50.0
    normalize_motion_mask: bool = True
    gated_coarse: bool = False
    roi_bbox: Optional[list[float]] = None
    use_roi_voxels: bool = False
    use_camera_offsets: bool = True
    strict_camera_offsets: bool = False
    offsets_file: str = ""
    learnable_camera_offsets: bool = False
    learnable_offsets_lr: float = 0.0001
    learnable_offsets_freeze_iter: int = 10000
    max_offset_clamp_s: float = 0.040
    offset_prior_sigma_s: float = 0.005
    lambda_offset_prior: float = 0.01
    lambda_trajectory: float = 0.0
    trajectory_track_file: str = ""
    trajectory_roi_bbox: Optional[list[float]] = None
    use_fourier_rigid_head: bool = False
    fourier_head_lr: float = 0.001
    fourier_head_freeze_iter: int = 500
    fourier_head_frequency_hz: float = 7.112
    fourier_head_learn_frequency: bool = False
    fourier_head_num_harmonics: int = 3
    fourier_head_pure_rigid: bool = False
    fourier_head_static_background: bool = False
    fourier_head_roi_bbox: Optional[list[float]] = None
    use_motion_components: bool = False
    num_motion_components: int = 1
    motion_components_type: str = "fourier"
    motion_components_lr: float = 0.001
    motion_components_responsibilities_lr: float = 0.01
    motion_components_ramp_start_iter: int = 1000
    motion_components_ramp_end_iter: int = 3000
    motion_components_lambda_res_max: float = 1.0
    motion_components_frequency_hz: float = 5.691
    motion_components_num_harmonics: int = 1
    motion_components_degree: int = 4
    motion_components_ema_interval: int = 0
    motion_components_max_amplitude_m: Optional[float] = 0.035
    motion_components_grad_clip: float = 0.1
    motion_components_lambda_amp_prior: float = 0.05
    motion_components_ref_amplitude_m: float = 0.025
    motion_components_gate_max_shared_amp_m: float = 0.045
    motion_components_gate_max_comp_disp_m: float = 0.045
    motion_components_gate_max_combined_disp_m: float = 0.200
    # W5 (T53): Reversible outer-loop component split and merge
    use_split_merge: bool = False
    split_merge_start_iter: int = 1500
    split_merge_interval: int = 1000
    split_merge_max_components: int = 4
    split_merge_min_support: float = 10.0
    split_merge_eval_window: int = 300
    split_merge_min_improvement: float = 0.05
    split_merge_cooldown_iters: int = 2000
    # Reusable static background & per-run appearance adaptation
    appearance_mode: Literal["none", "global_affine", "per_camera_affine"] = "per_camera_affine"
    appearance_warmup_iters: int = 150
    appearance_lr: float = 0.005
    lambda_appearance_reg: float = 0.01
    fg_init_mode: Literal["roi_pcd", "roi_random", "canonical_target"] = "roi_pcd"
    fg_roi_pad_m: float = 0.05
    fg_max_points: int = 80_000
    verify_bg_alignment: bool = True
    bg_alignment_min_psnr: float = 20.0


class ModelParams(StrictModel):
    """Scene/model params (``arguments/__init__.py: ModelParams``).

    ``source_path``/``model_path`` are normally *derived* from the scene name by the DAG's
    artifact wiring (T03/T05), not hand-set in a preset — they're exposed here so a preset can
    still pin them explicitly (matches how ``train_pump.sh`` invokes ``train.py -s ... --expname
    ...`` today) until that wiring lands.
    """

    sh_degree: int = 3
    source_path: str = ""
    model_path: str = ""
    images: str = "images"
    resolution: int = -1
    white_background: bool = True
    data_device: str = "cuda"
    eval: bool = True
    render_process: bool = False
    add_points: bool = False
    extension: str = ".png"
    llffhold: int = 8
    use_camera_offsets: bool = True
    strict_camera_offsets: bool = False
    offsets_file: str = ""
    learnable_camera_offsets: bool = False
    use_roi_voxels: bool = False
    use_fourier_rigid_head: bool = False
    aabb_percentile: float = 0.0
    deform_roi_only: bool = False
    deform_roi_bbox: Optional[list[float]] = None
    holdout_cameras: list[str] = Field(default_factory=list)
    background_asset: str = ""
    background_mode: Literal["none", "warm_start", "frozen_geom", "compositional"] = "none"
    canonical_target_ply: str = ""


class PipelineParams(StrictModel):
    """Renderer params (``arguments/__init__.py: PipelineParams``)."""

    convert_SHs_python: bool = False
    compute_cov3D_python: bool = False
    debug: bool = False
    gated_coarse: bool = False
    roi_bbox: Optional[list[float]] = None


# --- train / render / seg_extract (thin wrappers around the shared param groups above) -----


class TrainConfig(StrictModel):
    """``train.py`` extra flags not covered by the shared param groups."""

    ip: str = "127.0.0.1"
    port: int = 6009
    debug_from: int = -1
    detect_anomaly: bool = False
    test_iterations: list[int] = Field(default_factory=lambda: [3000, 7000, 14000])
    save_iterations: list[int] = Field(
        default_factory=lambda: [14000, 20000, 30000, 45000, 60000]
    )
    quiet: bool = False
    checkpoint_iterations: list[int] = Field(default_factory=list)
    start_checkpoint: Optional[str] = None
    expname: str = ""
    configs: str = ""
    seed: int = 6666


class RenderClusterConfig(StrictModel):
    """Flags for cluster-colored video rendering (stage ``render.cluster``, T32)."""

    camera: str = "cam01"
    fps: int = 25
    resolution_scale: float = 0.5
    side_by_side: bool = True
    add_labels: bool = True
    iteration: int = -1
    output_video: str = "cluster_video.mp4"
    quiet: bool = False


class RenderConfig(StrictModel):
    """``render.py`` flags (also shared, minus ``--configs``, by ``extract_trajectories.py``)."""

    impl: Literal["default", "cluster"] = "default"
    iteration: int = -1
    skip_train: bool = False
    skip_test: bool = False
    quiet: bool = False
    skip_video: bool = False
    configs: Optional[str] = None
    cluster: RenderClusterConfig = Field(default_factory=RenderClusterConfig)


class SegExtractConfig(StrictModel):
    """``motion-seg/motion_seg/extract_trajectories.py`` flags (beyond the shared param groups)."""

    iteration: int = -1
    configs: Optional[str] = None
    n_times: int = 60
    # "" => script computes "<model_path>/trajectories.npz" itself.
    out: str = ""


# --- segmentation: role "segment" with selectable implementations --------------------------


class SegmentRigidConfig(StrictModel):
    """``motion-seg/motion_seg/segment_rigid.py`` (segmentation Option B: rigidity-graph clustering)."""

    k: int = 12
    min_size: int = 15
    threshold_mult: float = 1.0
    opacity_thresh: float = 0.1
    # None => script computes "<out-without-ext>_preview.png"; "" explicitly skips.
    preview_png: Optional[str] = None


class SegmentMbsConfig(StrictModel):
    """``motion-seg/motion_seg/mbs_infer.py`` (segmentation Option A: MultiBodySync MotNet inference).

    ``checkpoint`` has no sensible default (it's a required CLI flag pointing at a downloaded
    ``.pth.tar``); left empty here and enforced by :meth:`SegmentConfig._check_impl_ready`.
    """

    checkpoint: str = ""
    n_points: int = 4000
    n_views: int = 4
    n_sub: int = 256
    opacity_thresh: float = 0.1
    alpha: float = 0.05
    seed: int = 0


class SegmentRigid2Config(StrictModel):
    """T18 ``segment.rigid2`` (proposal 06, ``docs/proposals/06-multiscale-snr-multiscale.md``):
    FFT denoising + calibrated rigidity z-scores + spectral partition. All fields map 1:1 to
    :func:`pipeline.vendored.host.rigidity_graph2.segment_by_rigidity2` kwargs, except
    ``opacity_thresh``/``gt_segmentation_path`` (stage-level, mirroring ``SegmentRigidConfig``).
    """

    k: int = 12
    min_size: int = 15
    opacity_thresh: float = 0.1
    denoise: bool = True
    # None => auto-detect from the moving points' mean power spectrum.
    drive_freq: Optional[float] = None
    harmonics: int = 3
    calibrate_sigma: bool = True
    # Significance cut for partition="components" when calibrate_sigma is on.
    z_thresh: float = 3.0
    # Legacy fallback path (calibrate_sigma=False): Otsu-log * threshold_mult, as segment.rigid.
    threshold_mult: float = 1.0
    partition: Literal["spectral", "components"] = "components"
    min_clusters: int = 2
    max_clusters: int = 50
    # 0 => eigengap model selection.
    n_clusters: int = 0
    # 0 => segment the full set; else FPS-subsample + q-NN label propagation.
    n_subsample: int = 0
    propagate_q: int = 3
    # Optional per-run GT path (set by benchmark harnesses, like seg_eval's recolored_ply);
    # only feeds the separability.json diagnostic, never the segmentation. "" => skip.
    gt_segmentation_path: str = ""


class SegmentKabschConfig(StrictModel):
    """T20 ``segment.kabsch`` (proposal 05): iterative Kabsch EM rigid-body clustering."""

    n_clusters: int = 0                     # 0 => BIC search over k_range
    k_range: list[int] = Field(default_factory=lambda: [2, 200])
    init: Literal["fft", "kmeans", "spectral"] = "fft"  # "spectral" = rigidity-affinity spectral seed (proposal 05 §4)
    max_iter: int = 30
    # Per-coordinate noise std; None => auto from trajectory energy median.
    sigma: Optional[float] = None
    spatial_prior: bool = False             # Potts k-NN prior (future work)
    greedy_split: bool = False              # post-EM BIC-guided split
    fps_subsample: int = 0                  # 0 => full set; else FPS + q-NN propagate
    propagate_q: int = 3
    drive_freq: Optional[float] = None      # for FFT-fingerprint init
    harmonics: int = 3
    tolerance: float = 1e-4
    min_size: int = 15
    opacity_thresh: float = 0.1
    rng_seed: int = 0


class SegmentMulticutConfig(StrictModel):
    """T23 ``segment.multicut``: multi-channel affinity graph fusion with lifted multicut solver."""

    k: int = 12
    radius_max: float = 0.05
    drive_freq: Optional[float] = 10.0
    use_appearance: bool = True
    use_motion: bool = True
    lifted_edges: bool = False
    lifted_k: int = 4
    lifted_min_dist: float = 0.05
    min_size: int = 15
    opacity_thresh: float = 0.1
    refine_kl: bool = True
    calibrate_on_gt: bool = False
    # Optional per-run GT path for diagnostic/calibration
    gt_segmentation_path: str = ""


class SegmentConfig(StrictModel):
    """Role ``segment``: picks + configures one of the segmentation implementations.

    This is the "role -> impl selection" the config layer owns (T02 scope) — the registry
    (T04) resolves ``impl`` to an actual registered stage class named e.g. ``segment.rigid`` /
    ``segment.mbs`` / ``segment.rigid2`` / ``segment.kabsch`` / ``segment.multicut``; this model only validates that
    the choice is coherent.
    """

    impl: Literal["rigid", "mbs", "rigid2", "kabsch", "multicut"] = "rigid"
    rigid: SegmentRigidConfig = Field(default_factory=SegmentRigidConfig)
    mbs: SegmentMbsConfig = Field(default_factory=SegmentMbsConfig)
    rigid2: SegmentRigid2Config = Field(default_factory=SegmentRigid2Config)
    kabsch: SegmentKabschConfig = Field(default_factory=SegmentKabschConfig)
    multicut: SegmentMulticutConfig = Field(default_factory=SegmentMulticutConfig)

    @model_validator(mode="after")
    def _check_impl_ready(self) -> "SegmentConfig":
        if self.impl == "mbs" and not self.mbs.checkpoint:
            raise ValueError(
                "segment.impl == 'mbs' requires segment.mbs.checkpoint to be set "
                "(path to a downloaded MultiBodySync checkpoint)"
            )
        return self


# --- ROI: motion gate + mask lift ----------------------------------------------------------


class RoiMotionGateConfig(StrictModel):
    """T19 ``roi.motion_gate`` (proposal 01): band-limited energy gate + k-NN dilation +
    rigidity-lock readmission.  All fields map 1:1 to
    :func:`pipeline.vendored.host.motion_gate.motion_gate` kwargs.
    """

    # None => auto-detect from the moving points' mean power spectrum.
    drive_freq: Optional[float] = None
    harmonics: int = 3
    # Number of k-NN hops to dilate the initial energy-gated moving region.
    dilation_hops: int = 1
    # Rigidity-lock readmission threshold, in units of the calibrated noise-floor sigma.
    readmit_mult: float = 3.0
    # k for the k-NN graph used in dilation + readmission.
    k: int = 12


class RoiMaskLiftConfig(StrictModel):
    """T22 ``roi.mask_lift`` (proposal 02): multi-view 2D masks lifted to 3D via depth
    rendering.  Host-side mask production (clean-plate diff) is configured here too.
    """

    # Directory containing per-camera per-frame mask images (or SAM outputs).
    masks_dir: str = ""
    ref_time: int = 0
    depth_tol: float = 0.02
    vote_thresh: float = 0.5
    dilation_hops: int = 1


class RoiConfig(StrictModel):
    """Role ``roi``: picks + configures one of the ROI extraction implementations.

    ``impl: "none"`` means the DAG contains no ``roi`` stage — current presets are unaffected.
    """

    impl: Literal["none", "motion_gate", "mask_lift", "mask_oracle"] = "none"
    motion_gate: RoiMotionGateConfig = Field(default_factory=RoiMotionGateConfig)
    mask_lift: RoiMaskLiftConfig = Field(default_factory=RoiMaskLiftConfig)

    @model_validator(mode="after")
    def _check_impl_ready(self) -> "RoiConfig":
        if self.impl == "mask_lift" and not self.mask_lift.masks_dir:
            raise ValueError(
                "roi.impl == 'mask_lift' requires roi.mask_lift.masks_dir to be set"
            )
        return self


# --- evaluation -----------------------------------------------------------------------------


class SegEvalConfig(StrictModel):
    """``motion-seg/motion_seg/evaluate_segmentation.py`` flags."""

    drop_floaters: bool = False
    recolored_ply: Optional[str] = None
    # None => script computes "<pred-without-ext>_vs_gt.png"; "" explicitly skips.
    comparison_png: Optional[str] = None
    top_n: int = 15
    # ``--bg-label LABEL|auto`` (2026-10-05 convention): None (default) = no GT-class
    # exclusion and no ari_within_roi score; an int excludes that GT label; "auto" opts
    # back into the legacy heuristic (exclude GT label 0 when it coexists with positive
    # labels — only valid if label 0 was verified to be background; USD traversal order
    # assigns labels arbitrarily).
    bg_label: Optional[int | Literal["auto"]] = None
    # T27: explicit key for the per-impl result file/artifact name (``seg_eval_result_<key>``).
    # Default None derives the key from the producing ``segment.*`` stage (Phase A behavior).
    # The experiment runner sets this to the segment *entry* name (e.g. ``rigid2_roi``) when
    # several spec entries share one stage impl (``segment.rigid2``), which the producing-stage
    # derivation cannot distinguish.
    result_impl: Optional[str] = None


# --- amplification ----------------------------------------------------------------------------

#: Fixed channel order used by core/render_amp.py / amp-ui/amp_ui/ampUI.py (positional indexing into
#: amp_factors/freq_cutoffs lists: [means3D, means2D, scales, rotations, opacity, shs, colors, cov3D],
#: matching ampUI.py's ``chanels_list``) — this is the canonical channel list for the new schema.
#: Scale comes before rotation (fixed 2026-10-06; it was previously swapped).
AMP_CHANNELS: tuple[str, ...] = (
    "pos3d",
    "pos2d",
    "scale",
    "rotation",
    "opacity",
    "SHs",
    "color",
    "cov3D",
)

#: amp-ui/amp_ui/ampUI.py's Streamlit method labels map to different underlying functions than core/render_amp.py's
#: CLI ``--method`` strings. The new schema standardizes on the CLI names; this alias table lets
#: a future UI/wrapper (T09/T15) translate the Streamlit label a user picks back to a canonical
#: ``AmpConfig.method`` value. See MIGRATION.md for the full reconciliation.
AMP_METHOD_ALIASES: dict[str, str] = {
    "base": "eulerian",
    "base segmented": "eulerian_mod",
    "abs": "eulerian_abs",
    "abs segmented": "eulerian_abs_mod",
}


class AmpChannelConfig(StrictModel):
    """Per-channel amplification settings. ``factor == -1`` means "don't amplify this channel"."""

    factor: float = -1.0
    freq_low: float = 0.0
    freq_high: float = 1.0


class AmpConfig(StrictModel):
    """``core/render_amp.py`` / ``amp-ui/amp_ui/ampUI.py`` flags."""

    method: Literal["eulerian", "eulerian_abs", "eulerian_mod", "eulerian_abs_mod"] = "eulerian"
    low_vram_mode: bool = False
    frozen_cam: bool = False
    video_path: str = "render.mp4"
    video_fps: int = 20
    skip_train: bool = False
    skip_test: bool = False
    skip_video: bool = False
    quiet: bool = False
    iteration: int = -1
    configs: Optional[str] = None
    # Per-part amplification + post-segmentation part-joining controls
    seg_labels: Optional[str] = None
    target_n_parts: Optional[int] = None
    part_merge_motion_weight: float = 1.0
    part_merge_spatial_weight: float = 0.25
    amplify_parts: Optional[list[int]] = None
    part_amp_factors: Optional[dict[int, float]] = None
    part_coherence: float = 0.0
    channels: dict[str, AmpChannelConfig] = Field(
        default_factory=lambda: {c: AmpChannelConfig() for c in AMP_CHANNELS}
    )

    @model_validator(mode="after")
    def _check_channels(self) -> "AmpConfig":
        unknown = set(self.channels) - set(AMP_CHANNELS)
        if unknown:
            raise ValueError(
                f"unknown amp channel(s) {sorted(unknown)}; must be one of {AMP_CHANNELS}"
            )
        if self.target_n_parts is not None and self.target_n_parts < 1:
            raise ValueError(f"amp.target_n_parts must be >= 1 when set, got {self.target_n_parts!r}")
        if not (0.0 <= self.part_coherence <= 1.0):
            raise ValueError(f"amp.part_coherence must be in [0.0, 1.0], got {self.part_coherence!r}")
        return self


# --- Isaac capture + prep -------------------------------------------------------------------


class LightingConfig(StrictModel):
    """``capture_config*.yaml: lighting`` — a headless render is black without this."""

    enabled: bool = True
    force: bool = False
    add_dome: bool = True
    dome_intensity: float = 1000.0
    # None | "generate" | a texture path.
    dome_texture: Optional[str] = None
    bg_base: list[int] = Field(default_factory=lambda: [6, 7, 11])
    bg_line: list[int] = Field(default_factory=lambda: [28, 32, 44])
    bg_dot: list[int] = Field(default_factory=lambda: [48, 54, 70])
    bg_step: int = 64
    add_distant: bool = True
    distant_intensity: float = 4000.0
    distant_elev_deg: float = 45.0
    distant_azim_deg: float = -45.0


class CaptureSceneConfig(StrictModel):
    usd_path: str = ""
    subject_prim: Optional[str] = None
    semantic_roots: list[str] = Field(default_factory=list)


class CaptureRigConfig(StrictModel):
    layout: str = "dome"
    n_cameras: int = 10
    radius_scale: float = 2.5
    n_rings: int = 3
    min_elev_deg: float = 15.0
    max_elev_deg: float = 75.0


class CaptureFrameConfig(StrictModel):
    """``capture_config*.yaml: capture`` section (renders as ``CaptureConfig.capture``)."""

    width: int = 1600
    height: int = 900
    vfov_deg: float = 45.0
    num_frames: int = 60
    rt_subframes: int = 8
    # None => script defaults to radius*0.05 / radius*4.0 at runtime.
    near: Optional[float] = None
    far: Optional[float] = None


class CaptureOutputConfig(StrictModel):
    capture_dir: str = ""
    instance_segmentation: bool = True
    semantic_segmentation: bool = True
    num_init_points: int = 100_000


class CaptureConfig(StrictModel):
    """``omni_capture.py`` + its ``capture_config*.yaml`` (stage ``capture.isaac``)."""

    headless: bool = True
    scene: CaptureSceneConfig = Field(default_factory=CaptureSceneConfig)
    rig: CaptureRigConfig = Field(default_factory=CaptureRigConfig)
    capture: CaptureFrameConfig = Field(default_factory=CaptureFrameConfig)
    output: CaptureOutputConfig = Field(default_factory=CaptureOutputConfig)
    lighting: LightingConfig = Field(default_factory=LightingConfig)


class ConvertConfig(StrictModel):
    """``omni_to_4dgs.py`` flags (stage ``convert``)."""

    name: str = "omni_scene"
    near: float = 0.1
    far: float = 1000.0
    target_radius: float = 4.0


class PrepSplitConfig(StrictModel):
    """``split_mesh.py`` flags (stage ``prep_split.default``)."""

    group: str = "CONJUNTO_BOMBAS"
    min_faces: int = 1
    preview: Optional[str] = None
    no_usd: bool = False
    weld_tol: float = 1e-5


class PrepMotionConfig(StrictModel):
    """``add_motion.py`` flags (stage ``prep_motion.default``).

    ``trans_amp_mm``/``rot_surface_mm`` stay in millimetres here (as authored); the script's
    internal conversion to stage units via the USD's ``metersPerUnit`` is a runtime detail, not
    a config concern.
    """

    group: str = "CONJUNTO_BOMBAS"
    num_frames: int = 60
    fps: float = 24.0
    trans_amp_mm: tuple[float, float] = (1.0, 4.0)
    rot_surface_mm: tuple[float, float] = (0.5, 3.0)
    rot_deg_max: float = 3.0
    freq: tuple[int, int] = (2, 5)
    # 0 = each part gets its own independent motion (finest GT segments); K>0 clusters parts
    # into K shared-motion groups.
    groups: int = 0
    exclude: list[str] = Field(default_factory=lambda: ["frame_base"])
    seed: int = 0
    plot: Optional[str] = None


# --- top-level ---------------------------------------------------------------------------------


class PipelineConfig(StrictModel):
    """The whole resolved, validated config for one run.

    Built by layering YAML presets (``base <- scene <- experiment``, see
    ``pipeline/config/resolver.py``) and validating the merged result against this schema.
    """

    name: str = "base"

    prep_split: PrepSplitConfig = Field(default_factory=PrepSplitConfig)
    prep_motion: PrepMotionConfig = Field(default_factory=PrepMotionConfig)
    capture: CaptureConfig = Field(default_factory=CaptureConfig)
    convert: ConvertConfig = Field(default_factory=ConvertConfig)

    model: ModelParams = Field(default_factory=ModelParams)
    pipeline_params: PipelineParams = Field(default_factory=PipelineParams)
    hidden: ModelHiddenParams = Field(default_factory=ModelHiddenParams)
    optim: OptimizationParams = Field(default_factory=OptimizationParams)
    train: TrainConfig = Field(default_factory=TrainConfig)
    render: RenderConfig = Field(default_factory=RenderConfig)

    seg_extract: SegExtractConfig = Field(default_factory=SegExtractConfig)
    segment: SegmentConfig = Field(default_factory=SegmentConfig)
    seg_eval: SegEvalConfig = Field(default_factory=SegEvalConfig)

    roi: RoiConfig = Field(default_factory=RoiConfig)

    amp: AmpConfig = Field(default_factory=AmpConfig)

    @model_validator(mode="after")
    def _sync_shared_param_group_flags(self) -> "PipelineConfig":
        """Keep shared flags synchronized across ModelParams, PipelineParams, ModelHiddenParams,
        and OptimizationParams when a preset sets a shared field in only one section.
        """
        opt_set = self.optim.model_fields_set
        model_set = self.model.model_fields_set
        pipe_set = self.pipeline_params.model_fields_set
        hidden_set = self.hidden.model_fields_set

        for shared_model_key in (
            "use_camera_offsets",
            "strict_camera_offsets",
            "offsets_file",
            "learnable_camera_offsets",
            "use_roi_voxels",
            "use_fourier_rigid_head",
        ):
            if shared_model_key in opt_set and shared_model_key not in model_set:
                setattr(self.model, shared_model_key, getattr(self.optim, shared_model_key))
            elif shared_model_key in model_set and shared_model_key not in opt_set:
                setattr(self.optim, shared_model_key, getattr(self.model, shared_model_key))

        for shared_pipe_key in ("gated_coarse", "roi_bbox"):
            if shared_pipe_key in opt_set and shared_pipe_key not in pipe_set:
                setattr(self.pipeline_params, shared_pipe_key, getattr(self.optim, shared_pipe_key))
            elif shared_pipe_key in pipe_set and shared_pipe_key not in opt_set:
                setattr(self.optim, shared_pipe_key, getattr(self.pipeline_params, shared_pipe_key))

        if "render_process" in model_set and "render_process" not in hidden_set:
            self.hidden.render_process = self.model.render_process
        elif "render_process" in hidden_set and "render_process" not in model_set:
            self.model.render_process = self.hidden.render_process

        if self.model.background_mode != "none" and not self.model.background_asset.strip():
            raise ValueError(
                f"model.background_mode={self.model.background_mode!r} requires a non-empty "
                "model.background_asset (bg_id or path to versioned background asset)"
            )

        return self
