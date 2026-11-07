from pathlib import Path

p = Path("scripts/eval_multiview_wobble.py")
text = p.read_text(encoding="utf-8").replace("\r\n", "\n")

target = """    parser.add_argument("--min-amp", type=float, default=DEFAULT_MIN_AMP_PX,
                        help="Minimum real amplitude in px to consider motion detectable")
    args = parser.parse_args()

    scene_path = Path(args.scene)
    render_path = Path(args.render_dir) if args.render_dir else None

    payload = evaluate_scene_multiview(
        scene_dir=scene_path,
        render_dir=render_path,
        f0=args.f0,
        fps=args.fps,
        trajectories_file=Path(args.trajectories) if args.trajectories else None,
        min_r2=args.min_r2,
        min_amp_px=args.min_amp,
    )"""

replacement = """    parser.add_argument("--min-amp", type=float, default=DEFAULT_MIN_AMP_PX,
                        help="Minimum real amplitude in px to consider motion detectable")
    parser.add_argument("--max-cameras", type=int, default=10,
                        help="Maximum number of cameras to evaluate")
    args = parser.parse_args()

    scene_path = Path(args.scene)
    render_path = Path(args.render_dir) if args.render_dir else None

    payload = evaluate_scene_multiview(
        scene_dir=scene_path,
        render_dir=render_path,
        f0=args.f0,
        fps=args.fps,
        trajectories_file=Path(args.trajectories) if args.trajectories else None,
        min_r2=args.min_r2,
        min_amp_px=args.min_amp,
        max_cameras=args.max_cameras,
    )"""

assert target in text, "Target block not found"
text = text.replace(target, replacement, 1)
p.write_text(text, encoding="utf-8")
print("Added --max-cameras argument successfully!")
