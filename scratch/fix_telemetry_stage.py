from pathlib import Path

def patch(file_path: Path):
    text = file_path.read_text(encoding='utf-8')
    text = text.replace('\r\n', '\n')

    # Update backward instrumentation with `stage == "fine"` and guarded `loss_res_val`
    old_inst = '''        # W4 Gradient and State Instrumentation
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
                    print(f"[W4 TELEMETRY iter {iteration}] alpha={alpha_val:.3f}, q1_mean={q1_mean:.4f}, q1_max={q1_max:.4f}, comp0_amp={c_amp:.2f} mm, loss_res={loss_res.item():.6f}")'''

    new_inst = '''        # W4 Gradient and State Instrumentation
        if stage == "fine" and motion_components is not None and getattr(motion_components, "is_active", True):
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
                    loss_res_val = loss_res.item() if ('loss_res' in locals() and loss_res is not None) else 0.0
                    print(f"[W4 TELEMETRY iter {iteration}] alpha={alpha_val:.3f}, q1_mean={q1_mean:.4f}, q1_max={q1_max:.4f}, comp0_amp={c_amp:.2f} mm, loss_res={loss_res_val:.6f}")'''

    assert old_inst in text, f'old_inst not found in {file_path}'
    text = text.replace(old_inst, new_inst, 1)
    file_path.write_text(text, encoding='utf-8')
    print(f'Successfully updated {file_path}')

if __name__ == '__main__':
    patch(Path('core/train.py'))
    patch(Path('orchestrator/pipeline/vendored/cuda/train.py'))
