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

import os
import random
import json
import numpy as np
from utils.system_utils import searchForMaxIteration
from scene.dataset_readers import sceneLoadTypeCallbacks
from scene.gaussian_model import GaussianModel
from scene.dataset import FourDGSdataset
from arguments import ModelParams
from utils.camera_utils import cameraList_from_camInfos, camera_to_JSON
from torch.utils.data import Dataset
from scene.dataset_readers import add_points
class Scene:

    gaussians : GaussianModel

    def __init__(self, args : ModelParams, gaussians : GaussianModel, load_iteration=None, shuffle=True, resolution_scales=[1.0], load_coarse=False):
        """b
        :param path: Path to colmap scene main folder.
        """
        self.model_path = args.model_path
        self.loaded_iter = None
        self.gaussians = gaussians
        
        if load_iteration:
            if load_iteration == -1:
                self.loaded_iter = searchForMaxIteration(os.path.join(self.model_path, "point_cloud"))
            else:
                self.loaded_iter = load_iteration
            print("Loading trained model at iteration {}".format(self.loaded_iter))

        self.train_cameras = {}
        self.test_cameras = {}
        self.video_cameras = {}
        if os.path.exists(os.path.join(args.source_path, "sparse")):
            scene_info = sceneLoadTypeCallbacks["Colmap"](args.source_path, args.images, args.eval, args.llffhold)
            dataset_type="colmap"
        elif os.path.exists(os.path.join(args.source_path, "transforms_train.json")):
            print("Found transforms_train.json file, assuming Blender data set!")
            scene_info = sceneLoadTypeCallbacks["Blender"](args.source_path, args.white_background, args.eval, args.extension)
            dataset_type="blender"
        elif os.path.exists(os.path.join(args.source_path, "poses_bounds.npy")):
            scene_info = sceneLoadTypeCallbacks["dynerf"](args.source_path, args.white_background, args.eval)
            dataset_type="dynerf"
        elif os.path.exists(os.path.join(args.source_path,"dataset.json")):
            scene_info = sceneLoadTypeCallbacks["nerfies"](args.source_path, False, args.eval)
            dataset_type="nerfies"
        elif os.path.exists(os.path.join(args.source_path,"train_meta.json")):
            scene_info = sceneLoadTypeCallbacks["PanopticSports"](args.source_path)
            dataset_type="PanopticSports"
        elif os.path.exists(os.path.join(args.source_path,"points3D_multipleview.ply")):
            use_offsets = getattr(args, "use_camera_offsets", True)
            offsets_file = getattr(args, "offsets_file", None) or None
            strict_offsets = getattr(args, "strict_camera_offsets", False)
            holdout_cameras = getattr(args, "holdout_cameras", None) or []
            try:
                scene_info = sceneLoadTypeCallbacks["MultipleView"](
                    args.source_path,
                    use_camera_offsets=use_offsets,
                    offsets_file=offsets_file,
                    strict_camera_offsets=strict_offsets,
                    holdout_cameras=holdout_cameras,
                )
            except TypeError:
                scene_info = sceneLoadTypeCallbacks["MultipleView"](
                    args.source_path, use_camera_offsets=use_offsets
                )
            dataset_type="MultipleView"

        else:
            assert False, "Could not recognize scene type!"
        self.maxtime = scene_info.maxtime
        self.dataset_type = dataset_type
        self.cameras_extent = scene_info.nerf_normalization["radius"]
        print("Loading Training Cameras")
        self.train_camera = FourDGSdataset(scene_info.train_cameras, args, dataset_type)
        print("Loading Test Cameras")
        self.test_camera = FourDGSdataset(scene_info.test_cameras, args, dataset_type)
        print("Loading Video Cameras")
        self.video_camera = FourDGSdataset(scene_info.video_cameras, args, dataset_type)

        # self.video_camera = cameraList_from_camInfos(scene_info.video_cameras,-1,args)
        pts_arr = np.asarray(scene_info.point_cloud.points)
        aabb_pct = float(getattr(args, "aabb_percentile", 0.0) or 0.0)
        if 0.0 < aabb_pct < 50.0 and len(pts_arr) >= 16:
            lo = np.percentile(pts_arr, aabb_pct, axis=0)
            hi = np.percentile(pts_arr, 100.0 - aabb_pct, axis=0)
            pad = np.maximum((hi - lo) * 0.15, 1e-3)
            xyz_min = (lo - pad).astype(pts_arr.dtype)
            xyz_max = (hi + pad).astype(pts_arr.dtype)
        else:
            xyz_max = pts_arr.max(axis=0)
            xyz_min = pts_arr.min(axis=0)
        if getattr(args, "deform_roi_only", False):
            raw_bbox = getattr(args, "deform_roi_bbox", None)
            if raw_bbox is None or len(raw_bbox) != 6:
                raise ValueError(
                    f"deform_roi_only requires a 6-element deform_roi_bbox [xmin,ymin,zmin,xmax,ymax,zmax], got {raw_bbox!r}"
                )
            b = tuple(float(v) for v in raw_bbox)
            if not (b[0] < b[3] and b[1] < b[4] and b[2] < b[5]):
                raise ValueError(f"Invalid deform_roi_bbox bounds (min must be < max): {b!r}")
            xyz_min = np.array(b[:3], dtype=pts_arr.dtype)
            xyz_max = np.array(b[3:], dtype=pts_arr.dtype)
            self.gaussians._deform_roi_bbox = b
            print(f"[H1] Focused HexPlane AABB and fine-stage deformation to deform_roi_bbox={b}")
        if args.add_points:
            print("add points.")
            # breakpoint()
            scene_info = scene_info._replace(point_cloud=add_points(scene_info.point_cloud, xyz_max=xyz_max, xyz_min=xyz_min))
        self.gaussians._deformation.deformation_net.set_aabb(xyz_max,xyz_min)
        if self.loaded_iter:
            self.gaussians.load_ply(os.path.join(self.model_path,
                                                           "point_cloud",
                                                           "iteration_" + str(self.loaded_iter),
                                                           "point_cloud.ply"))
            self.gaussians.load_model(os.path.join(self.model_path,
                                                    "point_cloud",
                                                    "iteration_" + str(self.loaded_iter),
                                                   ))
            if getattr(args, "learnable_camera_offsets", False):
                learned_off_file = os.path.join(self.model_path, "learned_offsets.json")
                if os.path.exists(learned_off_file):
                    try:
                        with open(learned_off_file, "r", encoding="utf-8") as f:
                            off_payload = json.load(f)
                        off_map = (
                            off_payload.get("current_offsets_s", off_payload)
                            if isinstance(off_payload, dict)
                            else {}
                        )
                        if hasattr(self, "train_camera") and hasattr(self.train_camera, "apply_offsets_dict"):
                            self.train_camera.apply_offsets_dict(off_map)
                        if hasattr(self, "test_camera") and hasattr(self.test_camera, "apply_offsets_dict"):
                            self.test_camera.apply_offsets_dict(off_map)
                        print(f"[W1] Loaded learned camera offsets from {learned_off_file}")
                    except Exception as e:
                        print(f"Warning: could not load learned camera offsets from {learned_off_file}: {e}")
            if getattr(args, "use_roi_voxels", False):
                roi_npz = os.path.join(args.source_path, "roi_voxels.npz")
                if os.path.exists(roi_npz):
                    try:
                        from scene.roi_grid import load_roi_grid
                        self.gaussians._roi_grid = load_roi_grid(roi_npz, device="cuda")
                        print(f"[ROI] Loaded voxel ROI from {roi_npz}")
                    except Exception as e:
                        print(f"Warning: could not load ROI grid from {roi_npz}: {e}")
            # W4 (T52): Load learned MotionComponents if checkpoint exists
            mc_pth = os.path.join(self.model_path, "motion_components.pth")
            mc_state = os.path.join(self.model_path, "motion_components_state.json")
            iter_path = os.path.join(self.model_path, f"point_cloud/iteration_{self.loaded_iter}")
            if not os.path.exists(mc_pth) and os.path.exists(os.path.join(iter_path, "motion_components.pth")):
                mc_pth = os.path.join(iter_path, "motion_components.pth")
                mc_state = os.path.join(iter_path, "motion_components_state.json")
            
            logits_pth = os.path.join(self.model_path, "motion_component_logits.pth")
            if not os.path.exists(logits_pth) and os.path.exists(os.path.join(iter_path, "motion_component_logits.pth")):
                logits_pth = os.path.join(iter_path, "motion_component_logits.pth")
            if os.path.exists(logits_pth):
                try:
                    import torch
                    device = "cuda" if torch.cuda.is_available() else "cpu"
                    self.gaussians._motion_component_logits = torch.load(logits_pth, map_location=device)
                    print(f"[W4] Loaded motion component logits shape {self.gaussians._motion_component_logits.shape} from {logits_pth}")
                except Exception as e:
                    print(f"Warning: could not load motion component logits from {logits_pth}: {e}")

            if os.path.exists(mc_pth) and os.path.exists(mc_state):
                try:
                    import torch
                    from scene.motion_components import (
                        MotionComponents,
                        FourierComponentTrajectory,
                        ChebyshevComponentTrajectory,
                    )
                    with open(mc_state, "r", encoding="utf-8") as f:
                        state = json.load(f)
                    
                    comps = []
                    fps = self.train_camera.fps if hasattr(self, "train_camera") else 20.004
                    for c_info in state.get("components", []):
                        c_type = c_info.get("type", "FourierComponentTrajectory")
                        pivot = c_info.get("pivot", [0.0, 0.0, 0.0])
                        if c_type == "FourierComponentTrajectory":
                            comp = FourierComponentTrajectory(
                                base_frequency_hz=c_info.get("base_frequency_hz", 5.691),
                                fps=fps,
                                num_harmonics=c_info.get("num_harmonics", 1),
                                init_pivot=pivot,
                            )
                        elif c_type == "ChebyshevComponentTrajectory":
                            comp = ChebyshevComponentTrajectory(
                                degree=c_info.get("degree", 4),
                                init_pivot=pivot,
                            )
                        else:
                            raise ValueError(f"Unknown component type: {c_type}")
                        comps.append(comp)
                    
                    mc = MotionComponents(
                        num_components=len(comps),
                        components=comps,
                        ramp_start_iter=state.get("ramp_start_iter", 1000),
                        ramp_end_iter=state.get("ramp_end_iter", 3000),
                        lambda_res_max=state.get("lambda_res_max", 1.0),
                        is_active=state.get("is_active", True),
                    )
                    device = "cuda" if torch.cuda.is_available() else "cpu"
                    mc.to(device)
                    mc.load_state_dict(torch.load(mc_pth, map_location=device), strict=False)
                    mc.eval()
                    self.gaussians.motion_components = mc
                    print(f"[W4] Loaded MotionComponents (K={mc.num_components}) from {mc_pth}")
                except Exception as e:
                    print(f"Warning: could not load MotionComponents from {mc_pth}: {e}")

            if getattr(args, "use_fourier_rigid_head", False):
                fh_pth = os.path.join(self.model_path, "fourier_head.pth")
                fh_state = os.path.join(self.model_path, "fourier_head_state.json")
                if os.path.exists(fh_pth) and os.path.exists(fh_state):
                    try:
                        import torch
                        from scene.fourier_rigid import FourierRigidHead
                        with open(fh_state, "r", encoding="utf-8") as f:
                            state = json.load(f)
                        fps = self.train_camera.fps if hasattr(self, "train_camera") else 20.0
                        img_len = getattr(self.train_camera.dataset, "image_length", 60) if hasattr(self, "train_camera") else 60
                        fh = FourierRigidHead(
                            base_frequency_hz=state["frequency_hz"],
                            num_harmonics=state["num_harmonics"],
                            fps=fps,
                            image_length=img_len,
                            pure_rigid=state.get("pure_rigid", False),
                            static_background=state.get("static_background", state.get("pure_rigid", False)),
                        ).cuda()
                        fh.load_state_dict(torch.load(fh_pth, map_location="cuda"), strict=False)
                        fh.eval()
                        self.gaussians.fourier_head = fh
                        print(f"[R9] Loaded FourierRigidHead ({state['frequency_hz']:.3f} Hz, pure_rigid={fh.pure_rigid}, static_bg={fh.static_background})")
                    except Exception as e:
                        print(f"Warning: could not load FourierRigidHead from {fh_pth}: {e}")

            # Reusable static background re-hydration (delta checkpoints)
            from scene.background_branch import (
                APPEARANCE_STATE_FILENAME,
                APPEARANCE_WEIGHTS_FILENAME,
                AppearanceAdapter,
                StaticBackgroundBranch,
                load_background_ref,
            )
            bg_ref = load_background_ref(iter_path) or load_background_ref(self.model_path)
            if bg_ref is not None:
                try:
                    import torch
                    bg_dir = getattr(args, "background_asset", "") or bg_ref.get("bg_asset_dir", "")
                    bg_mode = bg_ref.get("background_mode", "compositional")
                    dev = "cuda" if torch.cuda.is_available() else "cpu"
                    bg_branch = StaticBackgroundBranch(
                        asset_dir=bg_dir,
                        mode=bg_mode,
                        max_sh_degree=self.gaussians.max_sh_degree,
                        device=dev,
                        verify_hash=True,
                    )
                    self.gaussians.background_branch = bg_branch
                    print(
                        f"[BG-REUSE] Re-hydrated frozen background {bg_branch.bg_id!r} "
                        f"({bg_branch.num_points} pts, mode={bg_mode})"
                    )
                    app_pth = os.path.join(iter_path, APPEARANCE_WEIGHTS_FILENAME)
                    app_state = os.path.join(iter_path, APPEARANCE_STATE_FILENAME)
                    if not os.path.exists(app_pth):
                        app_pth = os.path.join(self.model_path, APPEARANCE_WEIGHTS_FILENAME)
                        app_state = os.path.join(self.model_path, APPEARANCE_STATE_FILENAME)
                    if os.path.exists(app_pth) and os.path.exists(app_state):
                        with open(app_state, "r", encoding="utf-8") as f:
                            a_meta = json.load(f)
                        adapter = AppearanceAdapter(
                            mode=a_meta.get("mode", "per_camera_affine"),
                            cam_names=a_meta.get("cam_names", []),
                            min_gain=a_meta.get("min_gain", 0.7),
                            max_gain=a_meta.get("max_gain", 1.3),
                            max_bias=a_meta.get("max_bias", 0.3),
                        ).to(dev)
                        adapter.load_state_dict(torch.load(app_pth, map_location=dev), strict=False)
                        adapter.eval()
                        self.gaussians.appearance_adapter = adapter
                        print(f"[BG-REUSE] Loaded AppearanceAdapter (mode={adapter.mode}) from {app_pth}")
                except Exception as e:
                    print(f"Warning: could not re-hydrate background_ref from {bg_ref}: {e}")
        else:
            bg_asset = str(getattr(args, "background_asset", "") or "").strip()
            bg_mode = str(getattr(args, "background_mode", "none") or "none").strip()
            if bg_asset and bg_mode != "none":
                from scene.background_branch import (
                    StaticBackgroundBranch,
                    filter_pcd_to_roi,
                    sample_roi_pcd,
                )
                if bg_mode == "warm_start":
                    # Arm B: load pretrained background PLY as fully trainable Gaussians
                    bg_ply = os.path.join(bg_asset, "background.ply") if os.path.isdir(bg_asset) else bg_asset
                    self.gaussians.init_from_ply_with_reset(bg_ply, self.cameras_extent)
                    print(f"[BG-REUSE] Arm B warm-start loaded {self.gaussians.get_xyz.shape[0]} trainable Gaussians from {bg_ply}")
                elif bg_mode in ("compositional", "frozen_geom"):
                    # Arm C / Arm D: frozen background branch + ROI-scoped foreground branch
                    bg_branch = StaticBackgroundBranch(
                        asset_dir=bg_asset,
                        mode=bg_mode,
                        max_sh_degree=self.gaussians.max_sh_degree,
                        device="cuda",
                        verify_hash=True,
                    )
                    self.gaussians.background_branch = bg_branch

                    roi_bbox = (
                        getattr(args, "deform_roi_bbox", None)
                        or getattr(args, "roi_bbox", None)
                        or bg_branch.roi_bbox
                    )
                    pad_m = float(getattr(args, "fg_roi_pad_m", 0.05) or 0.05)
                    fg_init_mode = str(getattr(args, "fg_init_mode", "roi_pcd") or "roi_pcd")
                    canon_ply = str(getattr(args, "canonical_target_ply", "") or "").strip()

                    if fg_init_mode == "canonical_target" and canon_ply:
                        self.gaussians.init_from_ply_with_reset(canon_ply, self.cameras_extent)
                    elif roi_bbox is not None:
                        if fg_init_mode == "roi_random":
                            fg_pcd = sample_roi_pcd(roi_bbox, n_points=4096, pad_m=pad_m)
                        else:
                            fg_pcd = filter_pcd_to_roi(scene_info.point_cloud, roi_bbox, pad_m=pad_m)
                        self.gaussians.create_from_pcd(fg_pcd, self.cameras_extent, self.maxtime)
                        # Focus HexPlane AABB tightly on the padded target ROI
                        b = [float(v) for v in roi_bbox]
                        roi_min = np.array([b[0] - pad_m, b[1] - pad_m, b[2] - pad_m], dtype=np.float32)
                        roi_max = np.array([b[3] + pad_m, b[4] + pad_m, b[5] + pad_m], dtype=np.float32)
                        self.gaussians._deformation.deformation_net.set_aabb(roi_max, roi_min)
                        self.gaussians._deformation = self.gaussians._deformation.to("cuda")
                    else:
                        self.gaussians.create_from_pcd(scene_info.point_cloud, self.cameras_extent, self.maxtime)

                    print(
                        f"[BG-REUSE] Attached {bg_mode} background {bg_branch.bg_id!r} "
                        f"({bg_branch.num_points} frozen pts) + {self.gaussians.get_xyz.shape[0]} FG pts"
                    )
                else:
                    raise ValueError(f"Unknown background_mode: {bg_mode!r}")
            else:
                self.gaussians.create_from_pcd(scene_info.point_cloud, self.cameras_extent, self.maxtime)

    def save(self, iteration, stage):
        if stage == "coarse":
            point_cloud_path = os.path.join(self.model_path, "point_cloud/coarse_iteration_{}".format(iteration))

        else:
            point_cloud_path = os.path.join(self.model_path, "point_cloud/iteration_{}".format(iteration))
        self.gaussians.save_ply(os.path.join(point_cloud_path, "point_cloud.ply"))
        self.gaussians.save_deformation(point_cloud_path)
        if getattr(self.gaussians, "background_branch", None) is not None:
            import torch
            from scene.background_branch import (
                APPEARANCE_STATE_FILENAME,
                APPEARANCE_WEIGHTS_FILENAME,
                save_background_ref,
            )
            n_fg = int(self.gaussians.get_xyz.shape[0])
            save_background_ref(point_cloud_path, self.gaussians.background_branch, n_fg_points=n_fg)
            save_background_ref(self.model_path, self.gaussians.background_branch, n_fg_points=n_fg)
            adapter = getattr(self.gaussians, "appearance_adapter", None)
            if adapter is not None:
                torch.save(adapter.state_dict(), os.path.join(point_cloud_path, APPEARANCE_WEIGHTS_FILENAME))
                torch.save(adapter.state_dict(), os.path.join(self.model_path, APPEARANCE_WEIGHTS_FILENAME))
                summary_txt = json.dumps(adapter.get_summary(), indent=2)
                with open(os.path.join(point_cloud_path, APPEARANCE_STATE_FILENAME), "w", encoding="utf-8") as f:
                    f.write(summary_txt)
                with open(os.path.join(self.model_path, APPEARANCE_STATE_FILENAME), "w", encoding="utf-8") as f:
                    f.write(summary_txt)
    def getTrainCameras(self, scale=1.0):
        return self.train_camera

    def getTestCameras(self, scale=1.0):
        return self.test_camera
    def getVideoCameras(self, scale=1.0):
        return self.video_camera
