from pathlib import Path

def patch_render_file(file_path: Path):
    text = file_path.read_text(encoding="utf-8")
    text = text.replace("\r\n", "\n")

    # 1. Update render_set signature and gts_path creation
    old_sig = '''def render_set(
    model_path, name, iteration, views, gaussians, pipeline, background, cam_type, fps=None
):
    render_path = os.path.join(model_path, name, "ours_{}".format(iteration), "renders")
    gts_path = os.path.join(model_path, name, "ours_{}".format(iteration), "gt")
    video_path = os.path.join(model_path, name, "ours_{}".format(iteration), "video_rgb.mp4")

    makedirs(render_path, exist_ok=True)
    makedirs(gts_path, exist_ok=True)'''

    new_sig = '''def render_set(
    model_path, name, iteration, views, gaussians, pipeline, background, cam_type, fps=None, skip_gt=True
):
    render_path = os.path.join(model_path, name, "ours_{}".format(iteration), "renders")
    gts_path = os.path.join(model_path, name, "ours_{}".format(iteration), "gt")
    video_path = os.path.join(model_path, name, "ours_{}".format(iteration), "video_rgb.mp4")

    makedirs(render_path, exist_ok=True)
    if not skip_gt:
        makedirs(gts_path, exist_ok=True)'''

    assert old_sig in text, f"old_sig not found in {file_path}"
    text = text.replace(old_sig, new_sig, 1)

    # 2. Guard GT frame writing
    old_gt = '''        if name in ["train", "test"]:
            if cam_type != "PanopticSports":
                gt = view.original_image[0:3, :, :]
            else:
                gt = view["image"].cuda()
            gt_frame = to8b(gt).transpose(1, 2, 0)
            out_gt_path = os.path.join(gts_path, "{0:05d}.png".format(idx))
            async_writer.submit(out_gt_path, gt_frame)'''

    new_gt = '''        if not skip_gt and name in ["train", "test"]:
            if cam_type != "PanopticSports":
                gt = view.original_image[0:3, :, :]
            else:
                gt = view["image"].cuda()
            gt_frame = to8b(gt).transpose(1, 2, 0)
            out_gt_path = os.path.join(gts_path, "{0:05d}.png".format(idx))
            async_writer.submit(out_gt_path, gt_frame)'''

    assert old_gt in text, f"old_gt not found in {file_path}"
    text = text.replace(old_gt, new_gt, 1)

    # 3. Update render_sets signature and call sites
    old_sets_sig = '''def render_sets(
    dataset: ModelParams,
    hyperparam,
    iteration: int,
    pipeline: PipelineParams,
    skip_train: bool,
    skip_test: bool,
    skip_video: bool,
    fps: Optional[float] = None,
):'''

    new_sets_sig = '''def render_sets(
    dataset: ModelParams,
    hyperparam,
    iteration: int,
    pipeline: PipelineParams,
    skip_train: bool,
    skip_test: bool,
    skip_video: bool,
    fps: Optional[float] = None,
    skip_gt: bool = True,
):'''

    assert old_sets_sig in text, f"old_sets_sig not found in {file_path}"
    text = text.replace(old_sets_sig, new_sets_sig, 1)

    # Pass skip_gt in render_sets calls
    old_call_train = '''                background,
                cam_type,
                fps=fps,
            )'''
    # We replace all occurrences of `fps=fps,\n            )` inside render_sets with `fps=fps,\n                skip_gt=skip_gt,\n            )`
    new_call_train = '''                background,
                cam_type,
                fps=fps,
                skip_gt=skip_gt,
            )'''
    text = text.replace(old_call_train, new_call_train)

    # 4. CLI Argument additions
    old_cli = '''    parser.add_argument("--skip_video", action="store_true")
    parser.add_argument("--configs", type=str)'''

    new_cli = '''    parser.add_argument("--skip_video", action="store_true")
    parser.add_argument("--skip_gt", action="store_true", default=True, help="Skip dumping redundant ground truth PNGs to disk (default: True)")
    parser.add_argument("--save_gt", dest="skip_gt", action="store_false", help="Explicitly dump ground truth PNGs to disk")
    parser.add_argument("--configs", type=str)'''

    assert old_cli in text, f"old_cli not found in {file_path}"
    text = text.replace(old_cli, new_cli, 1)

    # Pass skip_gt in main render_sets call
    old_main_call = '''        fps=getattr(args, "fps", None) or getattr(hyperparam, "fps", None),
    )'''
    new_main_call = '''        fps=getattr(args, "fps", None) or getattr(hyperparam, "fps", None),
        skip_gt=getattr(args, "skip_gt", True),
    )'''
    assert old_main_call in text, f"old_main_call not found in {file_path}"
    text = text.replace(old_main_call, new_main_call, 1)

    file_path.write_text(text, encoding="utf-8")
    print(f"Successfully patched {file_path}")

def patch_stage_render(file_path: Path):
    text = file_path.read_text(encoding="utf-8")
    text = text.replace("\r\n", "\n")

    old_args = '''            *bool_flag("skip_train", cfg.get("skip_train", False)),
            *bool_flag("skip_test", cfg.get("skip_test", False)),
            *bool_flag("skip_video", cfg.get("skip_video", False)),
            *bool_flag("quiet", cfg.get("quiet", False)),'''

    new_args = '''            *bool_flag("skip_train", cfg.get("skip_train", False)),
            *bool_flag("skip_test", cfg.get("skip_test", False)),
            *bool_flag("skip_video", cfg.get("skip_video", False)),
            *bool_flag("skip_gt", cfg.get("skip_gt", True)),
            *bool_flag("quiet", cfg.get("quiet", False)),'''

    assert old_args in text, f"old_args not found in {file_path}"
    text = text.replace(old_args, new_args, 1)

    file_path.write_text(text, encoding="utf-8")
    print(f"Successfully patched {file_path}")

if __name__ == "__main__":
    patch_render_file(Path("core/render.py"))
    patch_render_file(Path("orchestrator/pipeline/vendored/cuda/render.py"))
    patch_stage_render(Path("orchestrator/pipeline/stages/render.py"))
