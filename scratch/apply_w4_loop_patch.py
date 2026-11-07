from pathlib import Path

def patch(file_path: Path):
    text = file_path.read_text(encoding='utf-8')
    # normalize to \n
    text = text.replace('\r\n', '\n')

    # 1. Warm start init and EMA loop
    w4_loop_old = '''            if motion_components is not None and getattr(motion_components, "is_active", True):
                t_val = custom_time if custom_time is not None else viewpoint_cams[0].time
                t_tensor = torch.as_tensor(t_val, dtype=torch.float32, device=gaussians.get_xyz.device).view(1, 1).repeat(gaussians.get_xyz.shape[0], 1)
                m_hex, _, _, _, _ = gaussians._deformation(gaussians.get_xyz, gaussians._scaling, gaussians._rotation, gaussians._opacity, gaussians.get_features, t_tensor)
                h_res = m_hex - gaussians.get_xyz
                loss_res = motion_components.compute_residual_loss(h_res, gaussians, iteration)
                loss = loss + loss_res'''

    w4_loop_new = '''            if motion_components is not None and getattr(motion_components, "is_active", True):
                # Warm-start trajectory & logits at ramp_start_iter
                if iteration == motion_components.ramp_start_iter:
                    _initialize_components_from_residuals(gaussians, motion_components, opt)

                t_val = custom_time if custom_time is not None else viewpoint_cams[0].time
                t_tensor = torch.as_tensor(t_val, dtype=torch.float32, device=gaussians.get_xyz.device).view(1, 1).repeat(gaussians.get_xyz.shape[0], 1)
                m_hex, _, _, _, _ = gaussians._deformation(gaussians.get_xyz, gaussians._scaling, gaussians._rotation, gaussians._opacity, gaussians.get_features, t_tensor)
                h_res = m_hex - gaussians.get_xyz
                loss_res = motion_components.compute_residual_loss(h_res, gaussians, iteration)
                loss = loss + loss_res

                # Periodic EMA responsibility update
                ema_interval = getattr(opt, "motion_components_ema_interval", 250)
                if ema_interval > 0 and iteration > motion_components.ramp_start_iter and iteration % ema_interval == 0:
                    with torch.no_grad():
                        cand_disps = []
                        for comp in motion_components.components:
                            gk = comp(gaussians.get_xyz, t_tensor)
                            cand_disps.append(gk)
                        G_mat = torch.stack(cand_disps, dim=1)
                        motion_components.update_responsibilities_ema(gaussians, h_res, G_mat, beta=0.1)
                        print(f"[W4 EMA iter {iteration}] Updated responsibilities via EMA (interval={ema_interval})")'''

    assert w4_loop_old in text, f'w4_loop_old not found in {file_path}'
    text = text.replace(w4_loop_old, w4_loop_new, 1)

    # 2. Backward instrumentation & assertions
    backward_old = '''        loss.backward()
        if torch.isnan(loss).any():'''

    backward_new = '''        loss.backward()

        # W4 Gradient and State Instrumentation
        if motion_components is not None and getattr(motion_components, "is_active", True):
            alpha_val = motion_components.get_alpha(iteration)
            if iteration > motion_components.ramp_start_iter + 50:
                assert alpha_val > 0.0, f"Alpha must be nonzero after ramp start, got {alpha_val} at iter {iteration}"
                for p_name, p_param in motion_components.named_parameters():
                    if p_param.requires_grad and p_param.grad is not None:
                        assert torch.isfinite(p_param.grad).all(), f"Component parameter {p_name} has non-finite gradient at iter {iteration}"
                if gaussians._motion_component_logits is not None and gaussians._motion_component_logits.grad is not None:
                    assert torch.isfinite(gaussians._motion_component_logits.grad).all(), f"Logits have non-finite gradient at iter {iteration}"
            
            if iteration % 500 == 0:
                with torch.no_grad():
                    q_resp, _ = motion_components.get_responsibilities(gaussians)
                    q1_mean = float(q_resp[:, 0].mean().item())
                    q1_max = float(q_resp[:, 0].max().item())
                    c0 = motion_components.components[0]
                    c_amp = 0.0
                    if hasattr(c0, "a_trans"):
                        c_amp = float(torch.norm(torch.stack([c0.a_trans[0], c0.b_trans[0]])).item()) * 1000.0
                    print(f"[W4 TELEMETRY iter {iteration}] alpha={alpha_val:.3f}, q1_mean={q1_mean:.4f}, q1_max={q1_max:.4f}, comp0_amp={c_amp:.2f} mm, loss_res={loss_res.item():.6f}")

        if torch.isnan(loss).any():'''

    assert backward_old in text, f'backward_old not found in {file_path}'
    text = text.replace(backward_old, backward_new, 1)

    file_path.write_text(text, encoding='utf-8')
    print(f'Successfully patched {file_path}')

if __name__ == '__main__':
    patch(Path('core/train.py'))
    patch(Path('orchestrator/pipeline/vendored/cuda/train.py'))
