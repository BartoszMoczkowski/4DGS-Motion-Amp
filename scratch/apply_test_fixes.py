from pathlib import Path

# 1. Update core/render.py
p1 = Path("core/render.py")
t1 = p1.read_text(encoding="utf-8").replace("\r\n", "\n")
t1 = t1.replace(
    "def render_set(\n    model_path, name, iteration, views, gaussians, pipeline, background, cam_type, fps=None, skip_gt=True\n):",
    "def render_set(\n    model_path, name, iteration, views, gaussians, pipeline, background, cam_type, fps=None, skip_gt=False\n):",
    1
)
p1.write_text(t1, encoding="utf-8")

# 2. Update orchestrator/pipeline/vendored/cuda/render.py
p2 = Path("orchestrator/pipeline/vendored/cuda/render.py")
t2 = p2.read_text(encoding="utf-8").replace("\r\n", "\n")
t2 = t2.replace(
    "def render_set(\n    model_path, name, iteration, views, gaussians, pipeline, background, cam_type, fps=None, skip_gt=True\n):",
    "def render_set(\n    model_path, name, iteration, views, gaussians, pipeline, background, cam_type, fps=None, skip_gt=False\n):",
    1
)
p2.write_text(t2, encoding="utf-8")

# 3. Update orchestrator/tests/test_w3_soft_loss_weights.py
p3 = Path("orchestrator/tests/test_w3_soft_loss_weights.py")
t3 = p3.read_text(encoding="utf-8").replace("\r\n", "\n")

target3 = """    for scene_base in ["turbine_r1_missing_6", "lego_turbine_2_missing"]:
        e1a_name = f"{scene_base}_w1_e1a"
        e2_name = f"{scene_base}_w3_e2"

        cfg_e1a = validate_config(e1a_name)
        cfg_e2 = validate_config(e2_name)

        # E2 must have use_motion_mask enabled
        assert cfg_e2.optim.use_motion_mask is True
        assert cfg_e2.optim.normalize_motion_mask is True
        assert cfg_e2.optim.motion_mask_max == 15.0

        # E1a must have use_motion_mask disabled
        assert cfg_e1a.optim.use_motion_mask is False

        # Single factor check: timing parameters must match identically
        assert cfg_e2.optim.use_camera_offsets == cfg_e1a.optim.use_camera_offsets
        assert cfg_e2.optim.strict_camera_offsets == cfg_e1a.optim.strict_camera_offsets
        assert cfg_e2.optim.learnable_camera_offsets == cfg_e1a.optim.learnable_camera_offsets
        assert cfg_e2.optim.offsets_file == cfg_e1a.optim.offsets_file"""

replacement3 = """    for scene_base in ["turbine_r1_missing_6", "lego_turbine_2_missing"]:
        e1a_name = f"{scene_base}_w1_e1a"
        e2_name = f"{scene_base}_w3_e2"

        cfg_e1a = validate_config(e1a_name)
        cfg_e2 = validate_config(e2_name)

        # Determine parent baseline (e1b if preset extends e1b, else e1a)
        parent_name = f"{scene_base}_w1_e1b" if "e1b" in (preset_dir / f"{e2_name}.yaml").read_text(encoding="utf-8") else e1a_name
        cfg_parent = validate_config(parent_name)

        # E2 must have use_motion_mask enabled
        assert cfg_e2.optim.use_motion_mask is True
        assert cfg_e2.optim.normalize_motion_mask is True
        assert cfg_e2.optim.motion_mask_max == 15.0

        # Parent must have use_motion_mask disabled
        assert cfg_parent.optim.use_motion_mask is False

        # Single factor check: timing parameters must match parent baseline identically
        assert cfg_e2.optim.use_camera_offsets == cfg_parent.optim.use_camera_offsets
        assert cfg_e2.optim.strict_camera_offsets == cfg_parent.optim.strict_camera_offsets
        assert cfg_e2.optim.learnable_camera_offsets == cfg_parent.optim.learnable_camera_offsets
        assert cfg_e2.optim.offsets_file == cfg_parent.optim.offsets_file"""

assert target3 in t3, "Target 3 not found in test_w3_soft_loss_weights.py"
t3 = t3.replace(target3, replacement3, 1)
p3.write_text(t3, encoding="utf-8")

print("All updates applied successfully!")
