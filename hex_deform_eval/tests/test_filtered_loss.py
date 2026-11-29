import numpy as np
import torch

from hex_deform_eval.filtered_evaluation import normalized_mutual_information
from hex_deform_eval.filtered_loss import FILTER_ARMS, FilteredImageLoss, grayscale


def test_raw_filtered_loss_matches_grayscale_l1():
    torch.manual_seed(1)
    rendered = torch.rand(3, 32, 48, requires_grad=True)
    target = torch.rand(3, 32, 48)
    loss_fn = FilteredImageLoss("raw")

    loss = loss_fn(rendered, target)

    assert torch.isclose(loss, torch.abs(grayscale(rendered) - grayscale(target)).mean())
    loss.backward()
    assert torch.isfinite(rendered.grad).all()


def test_all_filter_arms_have_finite_gradients():
    for arm in FILTER_ARMS:
        rendered = torch.rand(3, 32, 48, requires_grad=True)
        target = torch.rand(3, 32, 48)
        loss_fn = FilteredImageLoss(arm)

        loss = loss_fn(rendered, target)
        loss.backward()

        assert loss_fn.transform(rendered).shape[1] == loss_fn.channels(arm)
        assert torch.isfinite(loss)
        assert torch.isfinite(rendered.grad).all()


def test_linear_filters_preserve_impulse_centroid():
    image = torch.zeros(3, 65, 65)
    image[:, 31, 33] = 1.0

    for arm in ("gaussian1", "gaussian2", "dog"):
        transformed = FilteredImageLoss(arm).transform(image)[0, 0].detach().numpy()
        if arm == "dog":
            y_max, x_max = np.unravel_index(np.argmax(transformed), transformed.shape)
            assert (x_max, y_max) == (33, 31)
            continue
        y, x = np.indices(transformed.shape)
        center_x = np.sum(x * transformed) / np.sum(transformed)
        center_y = np.sum(y * transformed) / np.sum(transformed)
        assert np.isclose(center_x, 33, atol=0.01)
        assert np.isclose(center_y, 31, atol=0.01)


def test_nmi_perfect_and_independent_labels():
    labels = np.array([0, 0, 1, 1])
    assert np.isclose(normalized_mutual_information(labels, labels), 1.0)
    assert normalized_mutual_information(labels, np.zeros_like(labels)) == 0.0
