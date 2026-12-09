"""tests/test_capture_studio.py

Unit tests for DahuaController, CaptureManager, and FastAPI Web Studio endpoints.
"""

from __future__ import annotations

import time
from pathlib import Path

import pytest

from rtsp_capture.cli import main as cli_main
from rtsp_capture.dahua_api import DahuaController
from rtsp_capture.manager import CaptureManager
from rtsp_capture.scale_calibration import (
    RIG_SCALE_FILENAME,
    SESSION_SCALE_FILENAME,
    CameraPairMeasurement,
    ScaleCalibrationStore,
    generate_recommended_pairs,
    solve_scale,
    to_meters,
)
from rtsp_capture.web_app import (
    BatchConfigRequest,
    ExposureRequest,
    FlashPairRequest,
    FlashRequest,
    PictureRequest,
    ScaleAddPairRequest,
    ScaleGenerateRequest,
    ScaleSettingsRequest,
    ScaleSolveRequest,
    ScaleUpdateMeasurementRequest,
    WhiteBalanceRequest,
    create_app,
)


@pytest.fixture
def dummy_config(tmp_path: Path) -> Path:
    cfg = tmp_path / "cameras.yaml"
    cfg.write_text(
        """
credentials:
  user: admin
  password: "test_password"

cameras:
  cam01: {ip: 192.168.3.184, subtype: 0}
  cam02: {ip: 192.168.3.159, subtype: 0}
  cam03: {ip: 192.168.3.162, subtype: 0}
""",
        encoding="utf-8",
    )
    return cfg


def test_dahua_controller_mock():
    ctrl = DahuaController(mock_mode=True)
    ctrl.register_camera("cam01", "192.168.3.184")

    # Color & White Balance
    ok, _ = ctrl.set_white_balance("cam01", style="Manual", gain_red=62, gain_blue=41)
    assert ok
    col = ctrl.get_color_config("cam01")
    assert col.wb_style == "Manual"
    assert col.gain_red == 62
    assert col.gain_blue == 41

    # Exposure
    ok, _ = ctrl.set_exposure("cam01", mode="Manual", shutter="1/250", gain_max=70)
    assert ok
    exp = ctrl.get_exposure_config("cam01")
    assert exp.mode == "Manual"
    assert exp.shutter == "1/250"
    assert exp.gain_max == 70

    # Snapshot returns valid JPEG
    jpeg = ctrl.get_snapshot("cam01")
    assert len(jpeg) > 100
    assert jpeg[:2] == b"\xff\xd8"  # JPEG SOI marker

    # Light Flash
    assert ctrl.flash_camera_light("cam01", duration_sec=0.2, pulses=2)


def test_capture_manager_mock(dummy_config: Path, tmp_path: Path):
    mgr = CaptureManager(dummy_config, mock_mode=True)
    assert len(mgr.cameras) == 3

    telem = mgr.get_telemetry()
    assert telem["state"] == "IDLE"
    assert telem["camera_count"] == 3
    assert telem["mock_mode"] is True

    # Probe in mock mode
    probe_res = mgr.probe_all(duration=1.0)
    assert len(probe_res) == 3
    for r in probe_res:
        assert r["ok"] is True
        assert r["srs"] >= 2

    # Start and stop recording
    rec_out = tmp_path / "test_recordings"
    mgr.start_recording(rec_out, session_name="test_run", duration_sec=1.0)
    time.sleep(0.3)
    t_active = mgr.get_telemetry()
    assert t_active["state"] == "RECORDING"

    mgr.stop_recording()
    t_idle = mgr.get_telemetry()
    assert t_idle["state"] == "IDLE"


def test_web_app_endpoint_logic(dummy_config: Path):
    mgr = CaptureManager(dummy_config, mock_mode=True)
    app = create_app(mgr)

    # Find registered endpoint functions
    routes = {route.path: route.endpoint for route in app.routes if hasattr(route, "endpoint")}

    # 1. /api/status
    status_fn = routes["/api/status"]
    status_data = status_fn()
    assert status_data["camera_count"] == 3
    assert "cam01" in status_data["cameras"]

    # 2. /api/cameras/{camera_id}/snapshot
    snap_fn = routes["/api/cameras/{camera_id}/snapshot"]
    resp_snap = snap_fn("cam01")
    assert resp_snap.media_type == "image/jpeg"
    assert resp_snap.body[:2] == b"\xff\xd8"

    # 3. /api/cameras/{camera_id}/flash
    flash_fn = routes["/api/cameras/{camera_id}/flash"]
    flash_res = flash_fn("cam01", FlashRequest(duration_sec=0.2, pulses=1))
    assert flash_res["status"] == "flashing"

    # 4. /api/cameras/batch-config
    batch_fn = routes["/api/cameras/batch-config"]
    batch_res = batch_fn(
        BatchConfigRequest(
            white_balance=WhiteBalanceRequest(style="Manual", gain_red=55, gain_blue=48),
            exposure=ExposureRequest(mode="Manual", shutter="1/200"),
            picture=PictureRequest(brightness=55, contrast=52),
        )
    )
    assert len(batch_res["updated_cameras"]) == 3
    assert batch_res["ok"] is True

    # Verify state was updated
    cam02_state = mgr.dahua.get_state("cam02")
    assert cam02_state.color.gain_red == 55
    assert cam02_state.color.brightness == 55
    assert cam02_state.color.contrast == 52
    assert cam02_state.exposure.shutter == "1/200"

    read_fn = next(
        route.endpoint
        for route in app.routes
        if route.path == "/api/cameras/{camera_id}/config" and "GET" in route.methods
    )
    readback = read_fn("cam02")
    assert readback["ok"] is True
    assert readback["color"]["brightness"] == 55
    assert readback["exposure"]["shutter"] == "1/200"

    # 5. /api/probe
    probe_fn = routes["/api/probe"]
    probe_res = probe_fn(duration=1.0)
    assert len(probe_res["probe_results"]) == 3


def test_dahua_controller_live_schema_and_readback(monkeypatch):
    ctrl = DahuaController()
    ctrl.register_camera("cam01", "192.168.3.183")
    values = {
        "VideoInWhiteBalance[0][0].Mode": "Auto",
        "VideoInWhiteBalance[0][0].GainRed": "75",
        "VideoInWhiteBalance[0][0].GainBlue": "30",
        "VideoInWhiteBalance[0][0].GainGreen": "50",
        "VideoInColor[0][0].Brightness": "55",
        "VideoInColor[0][0].Contrast": "52",
        "VideoInColor[0][0].Saturation": "50",
        "VideoInSharpness[0][0].Sharpness": "50",
        "VideoInExposure[0][0].Mode": "0",
        "VideoInExposure[0][0].Speed": "0",
        "VideoInExposure[0][0].GainMax": "50",
    }
    calls = []

    def fake_cgi(ip, script, params, method="GET"):
        if params["action"] == "getConfig":
            prefix = f"{params['name']}["
            text = "\r\n".join(
                f"table.{key}={value}"
                for key, value in values.items()
                if key.startswith(prefix)
            )
            return True, text + "\r\n"
        calls.append(params.copy())
        for key, value in params.items():
            if key != "action":
                values[key] = str(value)
        return True, "OK\r\n"

    monkeypatch.setattr(ctrl, "_cgi_request", fake_cgi)

    color = ctrl.get_color_config("cam01")
    exposure = ctrl.get_exposure_config("cam01")
    assert color.wb_style == "Auto"
    assert color.gain_red == 75
    assert color.gain_blue == 30
    assert color.brightness == 55
    assert color.contrast == 52
    assert exposure.mode == "Auto"

    ok, msg = ctrl.set_white_balance("cam01", style="Manual", gain_red=62, gain_blue=41)
    assert ok, msg
    assert calls[-1] == {
        "action": "setConfig",
        "VideoInWhiteBalance[0][0].Mode": "Manual",
        "VideoInWhiteBalance[0][0].GainRed": 62,
        "VideoInWhiteBalance[0][0].GainBlue": 41,
        "VideoInWhiteBalance[0][0].GainGreen": 50,
    }

    ok, msg = ctrl.set_picture("cam01", brightness=50, contrast=50, saturation=51, sharpness=60)
    assert ok, msg
    assert calls[-1] == {
        "action": "setConfig",
        "VideoInColor[0][0].Brightness": 50,
        "VideoInColor[0][0].Contrast": 50,
        "VideoInColor[0][0].Saturation": 51,
        "VideoInSharpness[0][0].Sharpness": 60,
    }

    ok, msg = ctrl.set_exposure("cam01", mode="Manual", shutter="1/200", gain_max=70)
    assert ok, msg
    assert calls[-1] == {
        "action": "setConfig",
        "VideoInExposure[0][0].Mode": 1,
        "VideoInExposure[0][0].Speed": 200,
        "VideoInExposure[0][0].GainMax": 70,
    }
    assert ctrl.get_state("cam01").exposure.shutter == "1/200"
    assert ctrl.get_state("cam01").exposure.gain_max == 70

    ok, msg = ctrl.set_exposure("cam01", mode="Auto")
    assert ok, msg
    assert calls[-1]["VideoInExposure[0][0].Mode"] == 0
    assert calls[-1]["VideoInExposure[0][0].Speed"] == 0
    assert ctrl.get_state("cam01").exposure.mode == "Auto"


def test_cgi_http_200_error_is_failure(monkeypatch):
    class ErrorResponse:
        status_code = 200
        text = "Error\r\nInvalid parameter"

    monkeypatch.setattr(
        "rtsp_capture.dahua_api.requests.Session.get",
        lambda *args, **kwargs: ErrorResponse(),
    )
    ctrl = DahuaController()
    ok, msg = ctrl._cgi_request("192.168.3.183", "configManager.cgi", {"action": "setConfig"})
    assert not ok
    assert "Invalid parameter" in msg


def test_web_app_batch_reports_partial_failure(dummy_config: Path, monkeypatch):
    mgr = CaptureManager(dummy_config, mock_mode=True)
    app = create_app(mgr)
    batch_fn = next(
        route.endpoint
        for route in app.routes
        if route.path == "/api/cameras/batch-config" and "POST" in route.methods
    )

    def partial_failure(camera_ids, **kwargs):
        return {
            cid: (cid != "cam02", "OK" if cid != "cam02" else "readback mismatch")
            for cid in camera_ids
        }

    monkeypatch.setattr(mgr.dahua, "batch_set_white_balance", partial_failure)
    result = batch_fn(
        BatchConfigRequest(
            white_balance=WhiteBalanceRequest(style="Manual", gain_red=55, gain_blue=48),
        )
    )
    assert result["ok"] is False
    assert result["results"]["white_balance"]["cam02"] == {
        "ok": False,
        "message": "readback mismatch",
    }


def test_dahua_lighting_v2_autodiscovery_and_scheme(monkeypatch):
    ctrl = DahuaController()
    ctrl.register_camera("cam01", "192.168.3.183")
    values = {
        "Lighting_V2[0][0][0].Mode": "Auto",
        "Lighting_V2[0][0][0].MiddleLight[0].Light": "50",
        "Lighting_V2[0][0][1].Mode": "Off",
        "Lighting_V2[0][0][1].NearLight[0].Light": "0",
        "Lighting_V2[0][0][1].Correction": "0",
        "LightingScheme[0][0].LightingMode": "AIMode",
    }
    set_calls = []

    def fake_cgi(ip, script, params, method="GET"):
        if params.get("action") == "getConfig":
            name = params["name"]
            text = "\r\n".join(
                f"table.{k}={v}" for k, v in values.items() if k.startswith(f"{name}[")
            )
            return (True, text + "\r\n") if text else (False, "Error")
        set_calls.append(params.copy())
        for k, v in params.items():
            if k != "action":
                values[k] = str(v)
        return True, "OK\r\n"

    monkeypatch.setattr(ctrl, "_cgi_request", fake_cgi)

    ok, msg = ctrl.set_lighting("cam01", mode="Manual", brightness=100)
    assert ok, msg
    assert ctrl.get_state("cam01").light.backend == "lighting_v2"
    # Scheme switched to WhiteMode first, then Lighting_V2 set to Manual
    assert set_calls[-2]["LightingScheme[0][0].LightingMode"] == "WhiteMode"
    assert set_calls[-1]["Lighting_V2[0][0][1].Mode"] == "Manual"
    assert set_calls[-1]["Lighting_V2[0][0][1].NearLight[0].Light"] == 100

    ok, msg = ctrl.set_lighting("cam01", mode="Off", brightness=0)
    assert ok, msg
    assert set_calls[-2]["Lighting_V2[0][0][1].Mode"] == "Off"
    assert set_calls[-1]["LightingScheme[0][0].LightingMode"] == "AIMode"


def test_dahua_lighting_v1_and_coaxial_fallback(monkeypatch):
    ctrl = DahuaController()
    ctrl.register_camera("cam01", "192.168.3.183")
    ctrl.register_camera("cam02", "192.168.3.159")

    v1_values = {
        "Lighting[0][0].Mode": "Off",
        "Lighting[0][0].MiddleLight[0].Light": "0",
        "Lighting[0][0].Correction": "50",
    }
    coax_calls = []

    def fake_cgi(ip, script, params, method="GET"):
        if ip == "192.168.3.183":
            if params.get("action") == "getConfig":
                if params["name"] == "Lighting":
                    return True, "\r\n".join(f"table.{k}={v}" for k, v in v1_values.items())
                return False, "Error\r\nUnsupported"
            for k, v in params.items():
                if k != "action":
                    v1_values[k] = str(v)
            return True, "OK"
        if script == "CoaxialControlIO.cgi":
            coax_calls.append(params.copy())
            return True, "OK"
        return False, "Error\r\nUnsupported"

    monkeypatch.setattr(ctrl, "_cgi_request", fake_cgi)

    ok1, msg1 = ctrl.set_lighting("cam01", mode="Manual", brightness=80)
    assert ok1, msg1
    assert ctrl.get_state("cam01").light.backend == "lighting_v1"

    ok2, msg2 = ctrl.set_lighting("cam02", mode="Manual", brightness=100)
    assert ok2, msg2
    assert ctrl.get_state("cam02").light.backend == "coaxial"
    assert coax_calls[-1]["info[0].IO"] == 1


def test_flash_reports_error_when_all_backends_fail(monkeypatch):
    ctrl = DahuaController()
    ctrl.register_camera("cam01", "192.168.3.183")
    monkeypatch.setattr(ctrl, "_cgi_request", lambda *a, **kw: (False, "HTTP 400: Bad Request"))

    ok = ctrl.flash_camera_light("cam01", duration_sec=0.2, pulses=1)
    assert ok is False
    assert ctrl.get_state("cam01").light.last_error is not None
    assert "Bad Request" in ctrl.get_state("cam01").light.last_error


def test_flash_camera_pair_and_cli_flash(dummy_config: Path):
    ctrl = DahuaController(mock_mode=True)
    ctrl.register_camera("cam01", "192.168.3.184")
    ctrl.register_camera("cam02", "192.168.3.159")

    res_sim = ctrl.flash_camera_pair("cam01", "cam02", duration_sec=0.15, pulses=1, mode="simultaneous")
    assert res_sim["ok"] is True
    ctrl.wait_for_flash("cam01", timeout=2.0)
    ctrl.wait_for_flash("cam02", timeout=2.0)

    res_alt = ctrl.flash_camera_pair("cam01", "cam02", duration_sec=0.15, pulses=1, mode="alternating")
    assert res_alt["ok"] is True
    ctrl.wait_for_flash("cam01", timeout=2.0)

    rc = cli_main(["flash", "-c", str(dummy_config), "--camera", "cam01", "--duration", "0.1", "--pulses", "1", "--mock"])
    assert rc == 0


def test_snapshot_cache_retains_last_good_frame_and_304(dummy_config: Path, monkeypatch):
    ctrl = DahuaController(mock_mode=False, snapshot_poll_interval=60.0)
    ctrl.register_camera("cam01", "192.168.3.183")
    fake_jpg = b"\xff\xd8\xff\xe0MOCK_LIVE_JPEG\xff\xd9"
    calls = {"n": 0}

    def fake_fetch(cid, subtype=1):
        calls["n"] += 1
        if calls["n"] == 1:
            return fake_jpg, None
        return None, "timeout"

    monkeypatch.setattr(ctrl, "_fetch_live_snapshot", fake_fetch)

    jpeg1, meta1 = ctrl.get_snapshot_cached("cam01")
    assert jpeg1 == fake_jpg
    assert meta1["seq"] == 1
    assert meta1["stale"] is False

    # Simulate a transient failure on the next poll: last valid JPEG must be preserved (not mock card!)
    ctrl._update_snapshot_entry("cam01")
    jpeg2, meta2 = ctrl.get_snapshot_cached("cam01")
    assert jpeg2 == fake_jpg
    assert meta2["stale"] is True
    assert meta2["error"] == "timeout"
    ctrl.close()

    # Verify 304 Not Modified via If-None-Match on FastAPI endpoint
    mgr = CaptureManager(dummy_config, mock_mode=True)
    app = create_app(mgr)
    snap_fn = next(
        route.endpoint
        for route in app.routes
        if route.path == "/api/cameras/{camera_id}/snapshot"
    )
    first = snap_fn("cam01")
    assert first.status_code == 200
    assert "ETag" in first.headers
    # In mock mode seq increments on each call; verify live cached ETag 304 behavior directly:
    mgr.dahua.mock_mode = False
    mgr.dahua._snapshot_cache["cam01"].jpeg = fake_jpg
    mgr.dahua._snapshot_cache["cam01"].seq = 42
    mgr.dahua._snapshot_cache["cam01"].captured_at = time.time()
    mgr.dahua._snapshot_cache["cam01"].last_requested_at = time.monotonic()
    mgr.dahua._snapshot_cache["cam01"].stale = False
    monkeypatch.setattr(mgr.dahua, "_ensure_snapshot_poller", lambda *a, **kw: None)
    not_mod = snap_fn("cam01", if_none_match='"42"')
    assert not_mod.status_code == 304


def test_scale_calibration_pairs_units_and_recording_attachment(dummy_config: Path, tmp_path: Path):
    # Pair generation across different rig sizes
    assert len(generate_recommended_pairs(["cam01", "cam02"])) == 1
    assert len(generate_recommended_pairs(["cam01", "cam02", "cam03"])) == 3
    p10 = generate_recommended_pairs([f"cam{i:02d}" for i in range(1, 11)])
    assert 5 <= len(p10) <= 8
    assert len({p.pair_id for p in p10}) == len(p10)

    # Unit conversions & validation
    assert to_meters(1425, "mm") == pytest.approx(1.425)
    assert to_meters(85.5, "cm") == pytest.approx(0.855)
    assert to_meters(1.2, "m") == pytest.approx(1.2)
    with pytest.raises(ValueError):
        to_meters(-5, "mm")

    # End-to-end manager + web endpoints + recording manifest attachment
    mgr = CaptureManager(dummy_config, mock_mode=True)
    app = create_app(mgr)
    routes = {(r.path, tuple(sorted(r.methods))): r.endpoint for r in app.routes if hasattr(r, "methods")}

    get_scale = routes[("/api/scale/measurements", ("GET",))]
    update_pair = routes[("/api/scale/pairs/{pair_id}", ("PUT",))]
    add_pair = routes[("/api/scale/pairs", ("POST",))]
    del_pair = routes[("/api/scale/pairs/{pair_id}", ("DELETE",))]
    regen_pairs = routes[("/api/scale/pairs/generate", ("POST",))]
    update_settings = routes[("/api/scale/settings", ("PUT",))]
    export_scale = routes[("/api/scale/export", ("GET",))]
    flash_pair = routes[("/api/cameras/flash-pair", ("POST",))]

    initial = get_scale()
    assert len(initial["pairs"]) == 3
    first_pid = initial["pairs"][0]["pair_id"]

    updated = update_pair(first_pid, ScaleUpdateMeasurementRequest(value=1250, unit="mm", notes="laser"))
    assert updated["summary"]["measured_count"] == 1
    assert (dummy_config.parent / RIG_SCALE_FILENAME).exists()

    # Regenerate preserves measured pairs
    regened = regen_pairs(ScaleGenerateRequest(target_count=2, preserve_measured=True))
    assert any(p["pair_id"] == first_pid and p["distance_m"] == pytest.approx(1.25) for p in regened["pairs"])

    # Settings + export + flash-pair
    set_res = update_settings(ScaleSettingsRequest(reference_point="tripod_mount", default_unit="cm"))
    assert set_res["reference_point"] == "tripod_mount"
    exp_resp = export_scale()
    assert exp_resp.status_code == 200
    assert b"tripod_mount" in exp_resp.body

    fp_res = flash_pair(FlashPairRequest(cam_a="cam01", cam_b="cam02", duration_sec=0.1, pulses=1))
    assert fp_res["ok"] is True

    # Delete & re-add a pair
    other_pid = next(p["pair_id"] for p in regened["pairs"] if p["pair_id"] != first_pid)
    del_pair(other_pid)
    a, b = other_pid.split("__")
    readded = add_pair(ScaleAddPairRequest(cam_a=a, cam_b=b, reason="Custom check"))
    assert any(p["pair_id"] == other_pid for p in readded["pairs"])

    # Recording automatically copies rig scale measurements into session dir & manifest
    rec_out = tmp_path / "recordings"
    mgr.start_recording(rec_out, session_name="scale_run", duration_sec=0.3)
    time.sleep(0.15)
    mgr.stop_recording()

    session_dir = rec_out / "scale_run"
    assert (session_dir / SESSION_SCALE_FILENAME).exists()
    import json
    manifest = json.loads((session_dir / "recording_manifest.json").read_text(encoding="utf-8"))
    assert manifest["scale_measurements"] == SESSION_SCALE_FILENAME
    assert manifest["scale_measured_pairs"] == 1


def test_scale_solver_txt_bin_outliers_and_cli(dummy_config: Path, tmp_path: Path):
    import json
    import struct

    # True scale = 0.25 meters per COLMAP scene unit
    # Camera centers in COLMAP coordinates (R = I => C = -t => t = -C):
    true_scale = 0.25
    centers = {
        "cam01": (0.0, 0.0, 0.0),
        "cam02": (4.0, 0.0, 0.0),   # d_colmap(1,2)=4.0 => d_real=1.00 m
        "cam03": (0.0, 3.0, 0.0),   # d_colmap(1,3)=3.0 => d_real=0.75 m, d_colmap(2,3)=5.0 => d_real=1.25 m
        "cam04": (4.0, 3.0, 0.0),   # d_colmap(1,4)=5.0 => d_real=1.25 m
    }

    # 1. Write COLMAP images.txt using image{k}.jpg naming (matches multipleview)
    sparse_txt_dir = tmp_path / "scene_txt" / "sparse_"
    sparse_txt_dir.mkdir(parents=True)
    lines = ["# Image list"]
    for idx, (cid, (cx, cy, cz)) in enumerate(centers.items(), start=1):
        lines.append(f"{idx} 1 0 0 0 {-cx} {-cy} {-cz} 1 image{idx}.jpg")
        lines.append("")
    (sparse_txt_dir / "images.txt").write_text("\n".join(lines), encoding="utf-8")

    # 2. Write COLMAP images.bin using cam0X/frame_00001.jpg naming
    sparse_bin_dir = tmp_path / "scene_bin" / "sparse" / "0"
    sparse_bin_dir.mkdir(parents=True)
    with (sparse_bin_dir / "images.bin").open("wb") as fh:
        fh.write(struct.pack("<Q", len(centers)))
        for idx, (cid, (cx, cy, cz)) in enumerate(centers.items(), start=1):
            fh.write(struct.pack("<idddddddi", idx, 1.0, 0.0, 0.0, 0.0, -cx, -cy, -cz, 1))
            fh.write(f"{cid}/frame_00001.jpg".encode("utf-8") + b"\x00")
            fh.write(struct.pack("<Q", 0))

    # Measurements: 3 exact pairs + 1 obvious typo outlier (cam01-cam04 = 2.50 m instead of 1.25 m)
    store = ScaleCalibrationStore(
        cameras=list(centers.keys()),
        pairs=[
            CameraPairMeasurement("cam01__cam02", "cam01", "cam02", distance_m=1.00, raw_value=100, unit="cm", status="measured"),
            CameraPairMeasurement("cam01__cam03", "cam01", "cam03", distance_m=0.75, raw_value=75, unit="cm", status="measured"),
            CameraPairMeasurement("cam02__cam03", "cam02", "cam03", distance_m=1.25, raw_value=125, unit="cm", status="measured"),
            CameraPairMeasurement("cam01__cam04", "cam01", "cam04", distance_m=2.50, raw_value=250, unit="cm", status="measured"),
        ],
    )
    meas_file = tmp_path / "rig_scale_measurements.json"
    meas_file.write_text(json.dumps(store.to_dict()), encoding="utf-8")

    # Solve against images.txt scene
    sol_txt = solve_scale(meas_file, tmp_path / "scene_txt")
    assert sol_txt["meters_per_scene_unit"] == pytest.approx(true_scale, rel=1e-6)
    assert sol_txt["fit_quality"]["n_inliers"] == 3
    assert sol_txt["fit_quality"]["n_outliers"] == 1
    assert sol_txt["fit_quality"]["rmse_mm"] == pytest.approx(0.0, abs=1e-3)
    outlier_rows = [r for r in sol_txt["pairs"] if r["is_outlier"]]
    assert len(outlier_rows) == 1 and outlier_rows[0]["pair_id"] == "cam01__cam04"

    # Solve against images.bin scene via CLI --save
    rc = cli_main([
        "solve-scale",
        "--model", str(tmp_path / "scene_bin"),
        "--measurements", str(meas_file),
        "--save",
    ])
    assert rc == 0
    saved = json.loads((tmp_path / "scene_bin" / "scene_scale.json").read_text(encoding="utf-8"))
    assert saved["meters_per_scene_unit"] == pytest.approx(true_scale, rel=1e-6)

    # Solve via FastAPI endpoint
    mgr = CaptureManager(dummy_config, mock_mode=True)
    mgr.scale_store = store
    app = create_app(mgr)
    solve_fn = next(r.endpoint for r in app.routes if getattr(r, "path", None) == "/api/scale/solve")
    api_sol = solve_fn(ScaleSolveRequest(model_path=str(tmp_path / "scene_bin")))
    assert api_sol["meters_per_scene_unit"] == pytest.approx(true_scale, rel=1e-6)
