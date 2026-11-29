import pytest
import torch

import hex_deform_eval.amplitude_sweep as sweep


def test_exposure_render_uses_exact_offsets_and_averages(monkeypatch):
    times = []

    def fake_render(*args, **kwargs):
        times.append(args[5])
        return torch.ones((1, 1, 3)) * args[5]

    monkeypatch.setattr(sweep, "render_known", fake_render)
    args = [None, None, None, None, None, 0.02, None, None, None]

    integrated = sweep.render_observation(*args, exposure=True)
    instantaneous = sweep.render_observation(*args, exposure=False)

    assert times[:5] == pytest.approx([0.016, 0.018, 0.02, 0.022, 0.024])
    assert torch.isclose(integrated.mean(), torch.tensor(0.02), atol=1e-7)
    assert torch.isclose(instantaneous.mean(), torch.tensor(0.02), atol=1e-7)
