#
# Copyright (C) 2023, Inria
# GRAPHDECO research group, https://team.inria.fr/graphdeco
# All rights reserved.
#
# This software is free for non-commercial, research and evaluation use 
# under the terms of the LICENSE.md file.
#
# For inquiries contact  george.drettakis@inria.fr
#

from argparse import ArgumentParser, Namespace
import sys
import os

class GroupParams:
    pass

class ParamGroup:
    def __init__(self, parser: ArgumentParser, name : str, fill_none = False):
        group = parser.add_argument_group(name)
        existing_options = set()
        for action in parser._actions:
            existing_options.update(action.option_strings)
        for key, value in vars(self).items():
            shorthand = False
            if key.startswith("_"):
                shorthand = True
                key = key[1:]
            opt_flag = "--" + key
            if opt_flag in existing_options:
                continue
            t = type(value)
            value = value if not fill_none else None 
            if shorthand:
                short_flag = "-" + key[0:1]
                short_flags = (short_flag,) if short_flag not in existing_options else ()
                if t == bool:
                    group.add_argument(opt_flag, *short_flags, default=value, action="store_true")
                else:
                    group.add_argument(opt_flag, *short_flags, default=value, type=t)
                existing_options.add(opt_flag)
                existing_options.update(short_flags)
            else:
                if t == bool:
                    group.add_argument(opt_flag, default=value, action="store_true")
                else:
                    group.add_argument(opt_flag, default=value, type=t)
                existing_options.add(opt_flag)

    def extract(self, args):
        group = GroupParams()
        for arg in vars(args).items():
            if arg[0] in vars(self) or ("_" + arg[0]) in vars(self):
                setattr(group, arg[0], arg[1])
        return group

class ModelParams(ParamGroup): 
    def __init__(self, parser, sentinel=False):
        self.sh_degree = 3
        self._source_path = ""
        self._model_path = ""
        self._images = "images"
        self._resolution = -1
        self._white_background = True
        self.data_device = "cuda"
        self.eval = True
        self.render_process=False
        self.add_points=False
        self.extension=".png"
        self.llffhold=8
        self.use_camera_offsets = True
        self.strict_camera_offsets = False
        self.offsets_file = ""
        self.learnable_camera_offsets = False
        self.use_roi_voxels = False
        self.use_fourier_rigid_head = False
        self.aabb_percentile = 0.0
        self.deform_roi_only = False
        self.deform_roi_bbox = None
        self.holdout_cameras = []
        self.background_asset = ""
        self.background_mode = "none"  # "none" | "warm_start" | "frozen_geom" | "compositional"
        self.canonical_target_ply = ""
        super().__init__(parser, "Loading Parameters", sentinel)

    def extract(self, args):
        g = super().extract(args)
        g.source_path = os.path.abspath(g.source_path)
        return g

class PipelineParams(ParamGroup):
    def __init__(self, parser):
        self.convert_SHs_python = False
        self.compute_cov3D_python = False
        self.debug = False
        self.gated_coarse = False # Enable Option B coarse-stage ROI deformation gating (R10)
        self.roi_bbox = None # Optional [xmin, ymin, zmin, xmax, ymax, zmax] 3D ROI box for gated coarse
        super().__init__(parser, "Pipeline Parameters")
class ModelHiddenParams(ParamGroup):
    def __init__(self, parser):
        self.net_width = 64 # width of deformation MLP, larger will increase the rendering quality and decrase the training/rendering speed.
        self.timebase_pe = 4 # useless
        self.defor_depth = 1 # depth of deformation MLP, larger will increase the rendering quality and decrase the training/rendering speed.
        self.posebase_pe = 10 # useless
        self.scale_rotation_pe = 2 # useless
        self.opacity_pe = 2 # useless
        self.timenet_width = 64 # useless
        self.timenet_output = 32 # useless
        self.bounds = 1.6 
        self.plane_tv_weight = 0.0001 # TV loss of spatial grid
        self.time_smoothness_weight = 0.01 # TV loss of temporal grid
        self.l1_time_planes = 0.0001  # TV loss of temporal grid
        self.regularizer_anneal_iter = 0 # Fine-stage iteration to anneal regularizers (0 = disabled)
        self.regularizer_anneal_type = "step" # "step" (default) or "linear"
        self.regularizer_anneal_end_iter = 0 # End iteration for linear anneal
        self.time_smoothness_weight_final = -1.0 # Target time_smoothness_weight (< 0 = keep initial)
        self.l1_time_planes_final = -1.0 # Target l1_time_planes (< 0 = keep initial)
        self.plane_tv_weight_final = -1.0 # Target plane_tv_weight (< 0 = keep initial)
        self.kplanes_config = {
                             'grid_dimensions': 2,
                             'input_coordinate_dim': 4,
                             'output_coordinate_dim': 32,
                             'resolution': [64, 64, 64, 25]  # [64,64,64]: resolution of spatial grid. 25: resolution of temporal grid, better to be half length of dynamic frames
                            }
        self.multires = [1, 2, 4, 8] # multi resolution of voxel grid
        self.no_dx=False # cancel the deformation of Gaussians' position
        self.no_grid=False # cancel the spatial-temporal hexplane.
        self.no_ds=False # cancel the deformation of Gaussians' scaling
        self.no_dr=False # cancel the deformation of Gaussians' rotations
        self.no_do=True # cancel the deformation of Gaussians' opacity
        self.no_dshs=True # cancel the deformation of SH colors.
        self.empty_voxel=False # useless
        self.grid_pe=0 # useless, I was trying to add positional encoding to hexplane's features
        self.static_mlp=False # useless
        self.apply_rotation=False # useless

        
        super().__init__(parser, "ModelHiddenParams")
        
class OptimizationParams(ParamGroup):
    def __init__(self, parser):
        self.dataloader=False
        self.zerostamp_init=False
        self.custom_sampler=None
        self.iterations = 30_000
        self.coarse_iterations = 3000
        self.position_lr_init = 0.00016
        self.position_lr_final = 0.0000016
        self.position_lr_delay_mult = 0.01
        self.position_lr_max_steps = 20_000
        self.deformation_lr_init = 0.00016
        self.deformation_lr_final = 0.000016
        self.deformation_lr_delay_mult = 0.01
        self.grid_lr_init = 0.0016
        self.grid_lr_final = 0.00016

        self.feature_lr = 0.0025
        self.opacity_lr = 0.05
        self.scaling_lr = 0.005
        self.rotation_lr = 0.001
        self.percent_dense = 0.01
        self.lambda_dssim = 0
        self.lambda_lpips = 0
        self.filter_loss_arm = ""
        self.lambda_filter = 0.0
        self.filter_loss_fine_only = True
        self.weight_constraint_init= 1
        self.weight_constraint_after = 0.2
        self.weight_decay_iteration = 5000
        self.opacity_reset_interval = 3000
        self.densification_interval = 100
        self.densify_from_iter = 500
        self.densify_until_iter = 15_000
        self.densify_grad_threshold_coarse = 0.0002
        self.densify_grad_threshold_fine_init = 0.0002
        self.densify_grad_threshold_after = 0.0002
        self.pruning_from_iter = 500
        self.pruning_interval = 100
        self.prune_min_points = 0
        self.prune_big_points_after_iter = -1
        self.max_points = 360000
        self.opacity_threshold_coarse = 0.005
        self.opacity_threshold_fine_init = 0.005
        self.opacity_threshold_fine_after = 0.005
        self.batch_size=1
        self.add_point=False
        self.use_motion_mask = False # Enable motion-mask weighted L1 loss (R2/W3)
        self.motion_mask_dir = "" # Optional custom directory containing motion masks
        self.motion_mask_max = 50.0 # Maximum loss weight multiplier for moving regions
        self.normalize_motion_mask = True # Unit mean normalization so E[w] = 1.0 (W3)
        self.gated_coarse = False # Enable Option B coarse-stage ROI deformation gating (R10)
        self.roi_bbox = None # Optional [xmin, ymin, zmin, xmax, ymax, zmax] 3D ROI box for gated coarse
        self.use_roi_voxels = False # Load <scene>/roi_voxels.npz voxel ROI (T41; densification-safe, overrides bbox)
        self.use_camera_offsets = True # Enable per-camera exposure offsets from offsets.json (R6)
        self.strict_camera_offsets = False # Require valid offsets.json with full camera coverage and no optical_offsets fallback (W1)
        self.offsets_file = "" # Optional explicit timing JSON path relative to source_path (W1)
        self.learnable_camera_offsets = False # Jointly learn residual exposure offsets (R7/W1)
        self.learnable_offsets_lr = 0.0001 # Learning rate for residual offsets optimizer
        self.learnable_offsets_freeze_iter = 10000 # Freeze offsets until this fine iteration
        self.max_offset_clamp_s = 0.040 # Secondary safety bound on absolute exposure offset in seconds (+/-40ms)
        self.offset_prior_sigma_s = 0.005 # Standard deviation in seconds for quadratic sidecar offset prior (W1)
        self.lambda_offset_prior = 0.01 # Weight for quadratic sidecar offset prior (W1)
        self.lambda_trajectory = 0.0 # Weight for 2D trajectory reprojection loss (R8)
        self.trajectory_track_file = "" # Path to trajectory tracks file (default: trajectory_tracks.json)
        self.trajectory_roi_bbox = None # Optional [xmin, ymin, zmin, xmax, ymax, zmax] 3D ROI box for trajectory loss
        self.use_fourier_rigid_head = False # Enable Fourier-rigid deformation head (R9)
        self.fourier_head_lr = 0.001 # Learning rate for Fourier head parameters
        self.fourier_head_freeze_iter = 500 # Freeze Fourier head for first N fine iterations
        self.fourier_head_frequency_hz = 7.112 # Base vibration frequency in Hz
        self.fourier_head_learn_frequency = False # Allow learning residual frequency offset
        self.fourier_head_num_harmonics = 3 # Number of Fourier harmonics
        self.fourier_head_pure_rigid = False # Strict pure rigid motion inside ROI (replaces HexPlane)
        self.fourier_head_static_background = False # Freeze non-ROI Gaussians at canonical pose (r14)
        self.fourier_head_roi_bbox = None # Optional [xmin, ymin, zmin, xmax, ymax, zmax] 3D ROI box
        # W4 (T52): Soft learned motion components parameters
        self.use_motion_components = False # Enable learned soft motion components (W4)
        self.num_motion_components = 1 # Number of components K
        self.motion_components_type = "fourier" # "fourier" or "chebyshev"
        self.motion_components_lr = 0.001 # Learning rate for component trajectory parameters
        self.motion_components_responsibilities_lr = 0.01 # Learning rate for responsibility logits
        self.motion_components_ramp_start_iter = 1000 # Iteration to begin ramping in components
        self.motion_components_ramp_end_iter = 3000 # Iteration when component ramp reaches 1.0
        self.motion_components_lambda_res_max = 1.0 # Peak weight for detached residual penalty
        self.motion_components_frequency_hz = 5.691 # Base frequency for Fourier components
        self.motion_components_num_harmonics = 1 # Number of harmonics (enforces Nyquist guardrail)
        self.motion_components_degree = 4 # Polynomial degree for Chebyshev components
        self.motion_components_ema_interval = 0 # Iteration interval for EMA responsibility update (0 to disable)
        # W5 (T53): Reversible outer-loop component split and merge
        self.use_split_merge = False # Enable reversible outer-loop split and merge (W5)
        self.split_merge_start_iter = 1500 # Iteration to begin testing structural proposals
        self.split_merge_interval = 1000 # Proposal frequency in fine iterations
        self.split_merge_max_components = 4 # Maximum allowed motion components (K_max)
        self.split_merge_min_support = 10.0 # Minimum component responsibility mass to allow split
        self.split_merge_eval_window = 300 # Held-out evaluation window length in iterations
        self.split_merge_min_improvement = 0.05 # Minimum held-out PSNR improvement for acceptance
        self.split_merge_cooldown_iters = 2000 # Cooldown iterations after rejection
        # Reusable static background & per-run appearance adaptation
        self.appearance_mode = "per_camera_affine" # "none" | "global_affine" | "per_camera_affine"
        self.appearance_warmup_iters = 150 # Static-region appearance warmup iterations before dynamic training
        self.appearance_lr = 0.005 # Learning rate for per-run appearance adapter
        self.lambda_appearance_reg = 0.01 # L2 anchor regularization for appearance adapter
        self.fg_init_mode = "roi_pcd" # "roi_pcd" | "roi_random" | "canonical_target"
        self.fg_roi_pad_m = 0.05 # Padding around roi_bbox (m) for foreground & moving shadow margin
        self.fg_max_points = 80000 # Max foreground/residual Gaussians in compositional mode
        self.verify_bg_alignment = True # Enforce pre-flight static-region PSNR gate before dynamic training
        self.bg_alignment_min_psnr = 20.0 # Minimum static-region PSNR (dB) after appearance warmup
        super().__init__(parser, "Optimization Parameters")

def get_combined_args(parser : ArgumentParser):
    cmdlne_string = sys.argv[1:]
    cfgfile_string = "Namespace()"
    args_cmdline = parser.parse_args(cmdlne_string)

    try:
        cfgfilepath = os.path.join(args_cmdline.model_path, "cfg_args")
        print("Looking for config file in", cfgfilepath)
        with open(cfgfilepath) as cfg_file:
            print("Config file found: {}".format(cfgfilepath))
            cfgfile_string = cfg_file.read()
    # WHY WOULD YOU ADD ONLY ALLOW TYPE ERRORS ????
    except:
        print("Config file not found at")
        pass
    args_cfgfile = eval(cfgfile_string)

    merged_dict = vars(args_cfgfile).copy()
    for k,v in vars(args_cmdline).items():
        if v != None:
            merged_dict[k] = v
    return Namespace(**merged_dict)
