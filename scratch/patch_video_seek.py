from pathlib import Path

p = Path("scripts/eval_multiview_wobble.py")
text = p.read_text(encoding="utf-8").replace("\r\n", "\n")

old_block = '''        # Video container fallback
        vid_cap = None
        if not render_frame_files and render_dir is not None:
            vid_candidates = [
                render_dir / f"{cid}.mp4",
                render_dir / f"{cid}_video.mp4",
                render_dir / f"video_{cid}.mp4",
                render_dir / "video_rgb.mp4",
            ]
            for vc in vid_candidates:
                if vc.is_file():
                    vid_cap = cv2.VideoCapture(str(vc))
                    break

        n_vid_frames = int(vid_cap.get(cv2.CAP_PROP_FRAME_COUNT)) if vid_cap is not None else 0
        if render_frame_files:
            n_frames = min(len(real_frame_files), len(render_frame_files))
        elif vid_cap is not None and n_vid_frames > 0:
            n_frames = min(len(real_frame_files), n_vid_frames)
        else:
            n_frames = len(real_frame_files)'''

new_block = '''        # Video container fallback
        vid_cap = None
        is_concatenated_video = False
        if not render_frame_files and render_dir is not None:
            vid_candidates = [
                (render_dir / f"{cid}.mp4", False),
                (render_dir / f"{cid}_video.mp4", False),
                (render_dir / f"video_{cid}.mp4", False),
                (render_dir / "video_rgb.mp4", True),
            ]
            for vc, is_concat in vid_candidates:
                if vc.is_file():
                    vid_cap = cv2.VideoCapture(str(vc))
                    is_concatenated_video = is_concat
                    break

        n_vid_frames = int(vid_cap.get(cv2.CAP_PROP_FRAME_COUNT)) if vid_cap is not None else 0
        if render_frame_files:
            n_frames = min(len(real_frame_files), len(render_frame_files))
        elif vid_cap is not None and n_vid_frames > 0:
            if is_concatenated_video:
                n_frames = len(real_frame_files)
                # Seek to camera offset in concatenated 4DGS render video
                camera_order = ["cam05", "cam01", "cam03", "cam04", "cam07", "cam08", "cam10", "cam06", "cam02", "cam09"]
                if cid in camera_order:
                    start_frame = camera_order.index(cid) * n_frames
                    vid_cap.set(cv2.CAP_PROP_POS_FRAMES, start_frame)
            else:
                n_frames = min(len(real_frame_files), n_vid_frames)
        else:
            n_frames = len(real_frame_files)'''

assert old_block in text, "old_block not found"
text = text.replace(old_block, new_block, 1)
p.write_text(text, encoding="utf-8")
print("Successfully patched video seeking in eval_multiview_wobble.py!")
