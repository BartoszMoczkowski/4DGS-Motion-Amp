"""rtsp_capture.web_app

FastAPI server providing REST endpoints, SSE telemetry, snapshot proxying,
and static frontend delivery for the Multi-Camera Capture Studio.
"""

from __future__ import annotations

import asyncio
import json
import time
from dataclasses import asdict
from pathlib import Path
from typing import Any

from fastapi import Body, FastAPI, Header, HTTPException, Request, Response
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from .manager import CaptureManager

STATIC_DIR = Path(__file__).parent / "static"


def _log_event(message: str) -> None:
    """Log key Capture Studio lifecycle events to stdout."""
    ts = time.strftime("%H:%M:%S")
    print(f"[{ts}] [STUDIO] {message}", flush=True)


class WhiteBalanceRequest(BaseModel):
    style: str = "Manual"  # "Auto", "Manual", "Custom"
    gain_red: int = Field(default=50, ge=0, le=100)
    gain_blue: int = Field(default=50, ge=0, le=100)
    gain_green: int = Field(default=50, ge=0, le=100)


class ExposureRequest(BaseModel):
    mode: str = "Manual"  # "Auto", "Manual"
    shutter: str = "1/100"
    gain_max: int = Field(default=50, ge=0, le=100)


class PictureRequest(BaseModel):
    brightness: int | None = Field(default=None, ge=0, le=100)
    contrast: int | None = Field(default=None, ge=0, le=100)
    saturation: int | None = Field(default=None, ge=0, le=100)
    sharpness: int | None = Field(default=None, ge=0, le=100)


class BatchConfigRequest(BaseModel):
    cameras: list[str] | None = None  # None = apply to all
    white_balance: WhiteBalanceRequest | None = None
    exposure: ExposureRequest | None = None
    picture: PictureRequest | None = None


class RecordStartRequest(BaseModel):
    session_name: str | None = None
    output_dir: str = "recordings"
    duration_sec: float | None = None
    auto_extract: bool = False


class FlashRequest(BaseModel):
    duration_sec: float = 3.0
    pulses: int = 3


class FlashPairRequest(BaseModel):
    cam_a: str
    cam_b: str
    mode: str = "simultaneous"  # "simultaneous" | "alternating"
    duration_sec: float = 4.0
    pulses: int = 4


class ScaleGenerateRequest(BaseModel):
    target_count: int | None = Field(default=None, ge=1, le=200)
    preserve_measured: bool = True


class ScaleAddPairRequest(BaseModel):
    cam_a: str
    cam_b: str
    reason: str = "Custom pair"


class ScaleUpdateMeasurementRequest(BaseModel):
    value: float | None = None
    unit: str | None = None
    status: str | None = None
    notes: str | None = None
    reference_point: str | None = None


class ScaleSettingsRequest(BaseModel):
    reference_point: str | None = None
    default_unit: str | None = None


class ScaleSolveRequest(BaseModel):
    model_path: str
    outlier_rel_thresh: float = Field(default=0.10, gt=0.0, lt=1.0)
    save_to_model_dir: bool = False


def create_app(manager: CaptureManager) -> FastAPI:
    app = FastAPI(title="Multi-Camera Capture Studio", version="1.0.0")

    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    # ------------------------------------------------------------------
    # Telemetry & Status
    # ------------------------------------------------------------------

    @app.get("/api/status")
    def get_status() -> dict[str, Any]:
        return manager.get_telemetry()

    @app.get("/api/events")
    async def sse_events(request: Request):
        """Server-Sent Events for real-time telemetry updates (2 Hz)."""
        async def event_generator():
            while True:
                if await request.is_disconnected():
                    break
                telem = manager.get_telemetry()
                yield f"data: {json.dumps(telem)}\n\n"
                await asyncio.sleep(0.5)

        return StreamingResponse(event_generator(), media_type="text/event-stream")

    # ------------------------------------------------------------------
    # Live Preview Snapshots
    # ------------------------------------------------------------------

    @app.get("/api/cameras/{camera_id}/snapshot")
    def get_snapshot(
        camera_id: str,
        if_none_match: str | None = Header(default=None),
    ):
        if not manager.dahua:
            raise HTTPException(status_code=500, detail="Controller not initialized")
        jpeg, meta = manager.dahua.get_snapshot_cached(camera_id, subtype=1)
        seq = int(meta.get("seq", 0))
        etag = f'"{seq}"'
        headers = {
            "Cache-Control": "no-cache, no-store, must-revalidate",
            "ETag": etag,
            "X-Frame-Seq": str(seq),
            "X-Captured-At": f"{float(meta.get('captured_at', 0.0)):.3f}",
            "X-Snapshot-Stale": "1" if meta.get("stale") else "0",
        }
        if meta.get("error"):
            headers["X-Snapshot-Error"] = str(meta["error"])[:180]

        if isinstance(if_none_match, str) and seq > 0 and if_none_match == etag:
            return Response(status_code=304, headers=headers)

        if jpeg is None:
            raise HTTPException(
                status_code=503,
                detail=meta.get("error") or f"Snapshot unavailable for {camera_id}",
            )
        return Response(
            content=jpeg,
            media_type="image/jpeg",
            headers=headers,
        )

    # ------------------------------------------------------------------
    # Camera Tuning & Identification
    # ------------------------------------------------------------------

    @app.get("/api/cameras/{camera_id}/config")
    def read_camera_config(camera_id: str):
        if not manager.dahua:
            raise HTTPException(status_code=500, detail="Controller not initialized")
        state = manager.dahua.get_state(camera_id)
        if not state:
            raise HTTPException(status_code=404, detail=f"Camera {camera_id} not found")
        color = manager.dahua.get_color_config(camera_id)
        color_error = state.error
        exposure = manager.dahua.get_exposure_config(camera_id)
        exposure_error = state.error
        errors = list(dict.fromkeys(error for error in (color_error, exposure_error) if error))
        return {
            "camera_id": camera_id,
            "ok": not errors,
            "error": "; ".join(errors) if errors else None,
            "color": asdict(color),
            "exposure": asdict(exposure),
        }

    @app.post("/api/cameras/{camera_id}/config")
    def update_camera_config(
        camera_id: str,
        wb: WhiteBalanceRequest | None = None,
        exp: ExposureRequest | None = None,
        pic: PictureRequest | None = None,
    ):
        if not manager.dahua:
            raise HTTPException(status_code=500, detail="Controller not initialized")
        results = {}
        if wb:
            ok, msg = manager.dahua.set_white_balance(
                camera_id,
                style=wb.style,
                gain_red=wb.gain_red,
                gain_blue=wb.gain_blue,
                gain_green=wb.gain_green,
            )
            results["white_balance"] = {"ok": ok, "message": msg}
        if exp:
            ok, msg = manager.dahua.set_exposure(
                camera_id,
                mode=exp.mode,
                shutter=exp.shutter,
                gain_max=exp.gain_max,
            )
            results["exposure"] = {"ok": ok, "message": msg}
        if pic:
            ok, msg = manager.dahua.set_picture(
                camera_id,
                brightness=pic.brightness,
                contrast=pic.contrast,
                saturation=pic.saturation,
                sharpness=pic.sharpness,
            )
            results["picture"] = {"ok": ok, "message": msg}
        state = manager.dahua.get_state(camera_id)
        return {
            "camera_id": camera_id,
            "ok": bool(results) and all(result["ok"] for result in results.values()),
            "results": results,
            "config": {
                "color": asdict(state.color),
                "exposure": asdict(state.exposure),
            } if state else None,
        }

    @app.post("/api/cameras/batch-config")
    def batch_update_config(req: BatchConfigRequest):
        if not manager.dahua:
            raise HTTPException(status_code=500, detail="Controller not initialized")
        cids = req.cameras or list(manager.cameras.keys())
        results = {}

        def normalize(res: dict[str, tuple[bool, str]]) -> dict[str, dict[str, Any]]:
            return {
                cid: {
                    "ok": res.get(cid, (False, "Timed out waiting for camera"))[0],
                    "message": res.get(cid, (False, "Timed out waiting for camera"))[1],
                }
                for cid in cids
            }

        if req.white_balance:
            res = manager.dahua.batch_set_white_balance(
                cids,
                style=req.white_balance.style,
                gain_red=req.white_balance.gain_red,
                gain_blue=req.white_balance.gain_blue,
                gain_green=req.white_balance.gain_green,
            )
            results["white_balance"] = normalize(res)
        if req.exposure:
            res = manager.dahua.batch_set_exposure(
                cids,
                mode=req.exposure.mode,
                shutter=req.exposure.shutter,
                gain_max=req.exposure.gain_max,
            )
            results["exposure"] = normalize(res)
        if req.picture:
            res = manager.dahua.batch_set_picture(
                cids,
                brightness=req.picture.brightness,
                contrast=req.picture.contrast,
                saturation=req.picture.saturation,
                sharpness=req.picture.sharpness,
            )
            results["picture"] = normalize(res)
        ok_all = bool(results) and all(
            result["ok"]
            for operation in results.values()
            for result in operation.values()
        )
        _log_event(f"Batch config applied to {len(cids)} camera(s): {'OK' if ok_all else 'PARTIAL/FAILED'}")
        return {
            "updated_cameras": cids,
            "ok": ok_all,
            "results": results,
        }

    @app.post("/api/cameras/{camera_id}/flash")
    def flash_camera(camera_id: str, req: FlashRequest = Body(default=FlashRequest())):
        if not manager.dahua:
            raise HTTPException(status_code=500, detail="Controller not initialized")
        state = manager.dahua.get_state(camera_id)
        if not state:
            raise HTTPException(status_code=404, detail=f"Camera {camera_id} not found")
        ok = manager.dahua.flash_camera_light(
            camera_id, duration_sec=req.duration_sec, pulses=req.pulses
        )
        msg = "OK" if ok else (state.light.last_error or "Flash command failed")
        _log_event(f"Flash {camera_id} (backend={state.light.backend}): {'OK' if ok else f'FAILED ({msg})'}")
        return {
            "camera_id": camera_id,
            "ok": ok,
            "status": "flashing" if ok else "failed",
            "duration": req.duration_sec,
            "backend": state.light.backend,
            "message": msg,
        }

    @app.post("/api/cameras/flash-pair")
    def flash_camera_pair(req: FlashPairRequest):
        if not manager.dahua:
            raise HTTPException(status_code=500, detail="Controller not initialized")
        if req.mode not in ("simultaneous", "alternating"):
            raise HTTPException(status_code=400, detail=f"Unsupported flash mode {req.mode!r}")
        if not manager.dahua.get_state(req.cam_a) or not manager.dahua.get_state(req.cam_b):
            raise HTTPException(status_code=404, detail="One or both cameras not found")
        res = manager.dahua.flash_camera_pair(
            req.cam_a,
            req.cam_b,
            duration_sec=req.duration_sec,
            pulses=req.pulses,
            mode=req.mode,
        )
        _log_event(
            f"Flash pair {req.cam_a} <-> {req.cam_b} ({req.mode}): "
            f"{'OK' if res.get('ok') else res.get('message', 'FAILED')}"
        )
        return res

    @app.post("/api/cameras/{camera_id}/light")
    def toggle_light(camera_id: str, mode: str = "Manual", brightness: int = 100):
        if not manager.dahua:
            raise HTTPException(status_code=500, detail="Controller not initialized")
        ok, msg = manager.dahua.set_lighting(camera_id, mode=mode, brightness=brightness)
        state = manager.dahua.get_state(camera_id)
        backend = state.light.backend if state else "unknown"
        _log_event(f"Light {camera_id} -> {mode} ({brightness}%, backend={backend}): {'OK' if ok else msg}")
        return {
            "camera_id": camera_id,
            "ok": ok,
            "mode": mode,
            "backend": backend,
            "message": msg,
        }

    # ------------------------------------------------------------------
    # Scale Calibration (Camera-Pair Distance Measurements)
    # ------------------------------------------------------------------

    @app.get("/api/scale/measurements")
    def get_scale_measurements():
        return manager.get_scale_calibration()

    @app.post("/api/scale/pairs/generate")
    def generate_scale_pairs(req: ScaleGenerateRequest = Body(default=ScaleGenerateRequest())):
        res = manager.regenerate_scale_pairs(
            target_count=req.target_count,
            preserve_measured=req.preserve_measured,
        )
        _log_event(f"Scale pairs regenerated: {len(res['pairs'])} pair(s) ({res['summary']['measured_count']} measured)")
        return res

    @app.post("/api/scale/pairs")
    def add_scale_pair(req: ScaleAddPairRequest):
        try:
            res = manager.add_scale_pair(req.cam_a, req.cam_b, reason=req.reason)
            _log_event(f"Scale pair added: {req.cam_a} <-> {req.cam_b}")
            return res
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc))

    @app.put("/api/scale/pairs/{pair_id}")
    def update_scale_measurement(pair_id: str, req: ScaleUpdateMeasurementRequest):
        try:
            res = manager.update_scale_measurement(
                pair_id=pair_id,
                value=req.value,
                unit=req.unit,
                status=req.status,
                notes=req.notes,
                reference_point=req.reference_point,
            )
            summary = res["summary"]
            if req.value is not None:
                _log_event(
                    f"Scale measurement saved: {pair_id} = {req.value} {req.unit or res['default_unit']} "
                    f"({summary['measured_count']}/{summary['total_pairs']} measured)"
                )
            elif req.status:
                _log_event(f"Scale pair {pair_id} marked {req.status}")
            return res
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc))
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc))

    @app.delete("/api/scale/pairs/{pair_id}")
    def delete_scale_pair(pair_id: str):
        try:
            res = manager.delete_scale_pair(pair_id)
            _log_event(f"Scale pair removed: {pair_id}")
            return res
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc))

    @app.put("/api/scale/settings")
    def update_scale_settings(req: ScaleSettingsRequest):
        try:
            return manager.update_scale_settings(
                reference_point=req.reference_point,
                default_unit=req.default_unit,
            )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc))

    @app.get("/api/scale/export")
    def export_scale_measurements():
        data = manager.get_scale_calibration()
        export_doc = {
            k: data[k]
            for k in ("schema_version", "updated_at", "reference_point", "default_unit", "cameras", "pairs")
            if k in data
        }
        return Response(
            content=json.dumps(export_doc, indent=2),
            media_type="application/json",
            headers={
                "Content-Disposition": 'attachment; filename="rig_scale_measurements.json"',
                "Cache-Control": "no-cache",
            },
        )

    @app.post("/api/scale/solve")
    def solve_rig_scale(req: ScaleSolveRequest):
        from .scale_calibration import solve_scale, write_scale_solution

        if manager.scale_store is None:
            raise HTTPException(status_code=500, detail="Scale calibration store not initialized")
        try:
            model_p = Path(req.model_path)
            sol = solve_scale(
                measurements=manager.scale_store,
                model_path=model_p,
                outlier_rel_thresh=req.outlier_rel_thresh,
            )
            if req.save_to_model_dir:
                out_dir = model_p.parent if model_p.is_file() else model_p
                sol["saved_to"] = str(write_scale_solution(sol, out_dir / "scene_scale.json"))
            _log_event(
                f"Scale solved for {model_p.name}: {sol['meters_per_scene_unit']:.6f} m/unit "
                f"(RMSE={sol['fit_quality']['rmse_mm']:.1f} mm, {sol['fit_quality']['n_inliers']} inliers)"
            )
            return sol
        except FileNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc))
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc))

    # ------------------------------------------------------------------
    # Probe & Diagnostics
    # ------------------------------------------------------------------

    @app.post("/api/probe")
    def run_probe(duration: float = 4.0):
        _log_event(f"Probing {len(manager.cameras)} camera(s) ({duration:.1f}s)...")
        results = manager.probe_all(duration=duration)
        online = sum(1 for r in results if r.get("ok"))
        _log_event(f"Probe complete: {online}/{len(results)} online")
        return {"probe_results": results}

    # ------------------------------------------------------------------
    # Recording
    # ------------------------------------------------------------------

    @app.post("/api/record/start")
    def start_recording(req: RecordStartRequest):
        try:
            out_p = Path(req.output_dir)
            if not out_p.is_absolute():
                out_p = manager.config_path.parent / out_p
            res = manager.start_recording(
                output_dir=out_p,
                session_name=req.session_name,
                duration_sec=req.duration_sec,
                auto_extract=req.auto_extract,
            )
            dur = f"{req.duration_sec}s" if req.duration_sec else "manual stop"
            _log_event(f"Recording started: {res['run_id']} ({dur}) -> {res['output_dir']}")
            return {"status": "started", "session": res}
        except Exception as exc:
            raise HTTPException(status_code=400, detail=str(exc))

    @app.post("/api/record/stop")
    def stop_recording():
        res = manager.stop_recording()
        _log_event(f"Recording stopped: {res.get('run_id')} (manifest: {res.get('manifest')})")
        return res

    @app.post("/api/record/extract")
    def extract_frames(recording_dir: str, out_dir: str, fps: float | None = None, tolerance: float | None = None):
        try:
            rec_p = Path(recording_dir)
            out_p = Path(out_dir)
            _log_event(f"Extracting synced frames: {rec_p} -> {out_p}")
            res = manager.run_extract(rec_p, out_p, fps=fps, tolerance=tolerance)
            _log_event(
                f"Extraction complete: {res.get('instants_kept')}/{res.get('instants_total')} instants kept"
            )
            return {"status": "extracted", "manifest": res}
        except Exception as exc:
            raise HTTPException(status_code=400, detail=str(exc))

    # Static assets
    if STATIC_DIR.exists():
        app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")

        @app.get("/", response_class=HTMLResponse)
        def index():
            index_path = STATIC_DIR / "index.html"
            if index_path.exists():
                return HTMLResponse(content=index_path.read_text(encoding="utf-8"))
            return HTMLResponse("<h1>Multi-Camera Capture Studio</h1><p>Frontend loading...</p>")

    return app
