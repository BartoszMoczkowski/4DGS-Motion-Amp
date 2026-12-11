"""Tests for background-reuse config schema, presets, bridge serialization, and TrainStage path translation."""

from __future__ import annotations

import runpy
from pathlib import Path

import pytest
from pydantic import ValidationError

from pipeline.config.bridge import render_bridge_source
from pipeline.config.models import PipelineConfig
from pipeline.config.resolver import resolve_preset


def test_bg_reuse_presets_validate():
    base_cfg = resolve_preset("bg_reuse_base")
    assert base_cfg["model"]["background_mode"] == "none"
    assert base_cfg["optim"]["appearance_mode"] == "per_camera_affine"
    assert base_cfg["optim"]["fg_max_points"] == 80_000

    cfg_812 = resolve_preset("bg_reuse_8_12")
    assert cfg_812["model"]["background_asset"] == "8_12_background"
    assert cfg_812["model"]["background_mode"] == "compositional"
    assert cfg_812["optim"]["appearance_mode"] == "per_camera_affine"


def test_background_mode_requires_asset():
    with pytest.raises(ValidationError, match="requires a non-empty"):
        PipelineConfig(model={"background_mode": "compositional", "background_asset": ""})


def test_bridge_roundtrips_background_fields(tmp_path: Path):
    cfg = PipelineConfig(**resolve_preset("bg_reuse_8_12")).model_dump()
    src = render_bridge_source(cfg)
    bridge_file = tmp_path / "bridge.py"
    bridge_file.write_text(src, encoding="utf-8")
    ns = runpy.run_path(str(bridge_file))

    assert ns["ModelParams"]["background_asset"] == "8_12_background"
    assert ns["ModelParams"]["background_mode"] == "compositional"
    assert ns["OptimizationParams"]["appearance_mode"] == "per_camera_affine"
    assert ns["OptimizationParams"]["appearance_warmup_iters"] == 150
    assert ns["OptimizationParams"]["fg_max_points"] == 80_000
    assert ns["OptimizationParams"]["verify_bg_alignment"] is True
