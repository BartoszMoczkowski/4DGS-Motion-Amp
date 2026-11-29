import torch

from hex_deform_eval.known_motion_oracle import freeze_housing_gradients


def test_freeze_housing_gradients_preserves_only_static_updates():
    gaussians = type("Gaussians", (), {})()
    gaussians._xyz = torch.ones((4, 3), requires_grad=True)
    gaussians._scaling = torch.ones((4, 3), requires_grad=True)
    gaussians._rotation = torch.ones((4, 4), requires_grad=True)
    housing = torch.tensor([True, True, False, False])
    freeze_housing_gradients(gaussians, housing)

    loss = sum(tensor.sum() for tensor in (gaussians._xyz, gaussians._scaling, gaussians._rotation))
    loss.backward()

    for tensor in (gaussians._xyz, gaussians._scaling, gaussians._rotation):
        assert torch.count_nonzero(tensor.grad[:2]) == 0
        assert torch.all(tensor.grad[2:] == 1)
