from __future__ import annotations

import importlib.util
from pathlib import Path

import torch
import torch.nn as nn

_DISPATCH_PATH = Path(__file__).resolve().parents[2] / "core" / "scene" / "deformation_dispatch.py"
_SPEC = importlib.util.spec_from_file_location("deformation_dispatch", _DISPATCH_PATH)
assert _SPEC is not None and _SPEC.loader is not None
_MOD = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(_MOD)
dispatch_deformation = _MOD.dispatch_deformation


class _DummyDeformNet(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.offset = nn.Parameter(torch.tensor([0.25, -0.5, 0.75]))

    def forward(self, means3D, scales, rotations, opacity, shs, time):
        dx = self.offset.view(1, 3) * (1.0 + time)
        return means3D + dx, scales + 0.1, rotations + 0.05, opacity + 0.02, shs + 0.01


class _DummyPC:
    def __init__(self, bbox=None) -> None:
        self._deformation = _DummyDeformNet()
        if bbox is not None:
            self._deform_roi_bbox = bbox


def test_dispatch_deformation_roi_bbox_keeps_outer_static_and_propagates_grad():
    means = torch.tensor(
        [
            [0.0, 0.0, 0.0],     # inside [-1, -1, -1, 1, 1, 1]
            [0.5, -0.5, 0.8],    # inside
            [5.0, 0.0, 0.0],     # outside X
            [0.0, -3.0, 0.0],    # outside Y
        ],
        dtype=torch.float32,
        requires_grad=True,
    )
    scales = torch.ones((4, 3), dtype=torch.float32, requires_grad=True)
    rots = torch.zeros((4, 4), dtype=torch.float32, requires_grad=True)
    op = torch.zeros((4, 1), dtype=torch.float32, requires_grad=True)
    shs = torch.zeros((4, 16, 3), dtype=torch.float32, requires_grad=True)
    time = torch.full((4, 1), 0.5, dtype=torch.float32)

    pc = _DummyPC(bbox=(-1.0, -1.0, -1.0, 1.0, 1.0, 1.0))
    m_out, s_out, r_out, o_out, sh_out, h_res = dispatch_deformation(
        pc=pc,
        means3D=means,
        scales=scales,
        rotations=rots,
        opacity=op,
        shs=shs,
        time=time,
        stage="fine",
        return_residual=True,
    )

    assert torch.allclose(h_res[:2], torch.tensor([[0.375, -0.75, 1.125]] * 2))
    assert torch.equal(m_out[2:], means[2:])
    assert torch.equal(s_out[2:], scales[2:])
    assert torch.equal(r_out[2:], rots[2:])
    assert torch.equal(o_out[2:], op[2:])
    assert torch.equal(sh_out[2:], shs[2:])
    assert torch.all(h_res[2:] == 0)

    loss = m_out.sum() + s_out.sum()
    loss.backward()
    assert means.grad is not None and torch.allclose(means.grad, torch.ones_like(means))
    assert scales.grad is not None and torch.allclose(scales.grad, torch.ones_like(scales))
    assert pc._deformation.offset.grad is not None and torch.all(pc._deformation.offset.grad != 0)


def test_dispatch_deformation_no_roi_bbox_deforms_all():
    means = torch.tensor([[0.0, 0.0, 0.0], [5.0, 0.0, 0.0]], dtype=torch.float32)
    scales = torch.ones((2, 3), dtype=torch.float32)
    rots = torch.zeros((2, 4), dtype=torch.float32)
    op = torch.zeros((2, 1), dtype=torch.float32)
    shs = torch.zeros((2, 16, 3), dtype=torch.float32)
    time = torch.full((2, 1), 0.5, dtype=torch.float32)

    pc = _DummyPC(bbox=None)
    _, _, _, _, _, h_res = dispatch_deformation(
        pc=pc,
        means3D=means,
        scales=scales,
        rotations=rots,
        opacity=op,
        shs=shs,
        time=time,
        stage="fine",
        return_residual=True,
    )
    assert torch.allclose(h_res[0], torch.tensor([0.375, -0.75, 1.125]))
    assert torch.allclose(h_res[1], torch.tensor([0.375, -0.75, 1.125]))
