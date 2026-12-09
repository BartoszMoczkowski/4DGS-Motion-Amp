"""rtsp_capture.dahua_api

Dahua IP Camera HTTP CGI interface and offline simulation engine.

Handles:
- White balance (Auto / Manual / Gains)
- Exposure & Shutter controls
- Picture settings (Brightness, Contrast, Saturation, Sharpness)
- Illuminator / White light controls with runtime CGI schema auto-discovery
  (Lighting_V2 + LightingScheme, Lighting v1, CoaxialControlIO fallback)
- Hardware camera identification (single-camera and camera-pair flashing)
- Low-resolution snapshot retrieval (/cgi-bin/snapshot.cgi) with per-camera
  persistent HTTP sessions and an on-demand 2 FPS in-memory snapshot cache
- Complete offline mock simulator for development without live cameras
"""

from __future__ import annotations

import io
import math
import re
import threading
import time
from dataclasses import dataclass, field
from typing import Any

try:
    import requests
    from requests.adapters import HTTPAdapter
    from requests.auth import HTTPDigestAuth
except ImportError:  # pragma: no cover
    requests = None
    HTTPAdapter = None
    HTTPDigestAuth = None

try:
    from PIL import Image, ImageDraw, ImageFont
except ImportError:  # pragma: no cover
    Image = None
    ImageDraw = None
    ImageFont = None


_LIGHTING_V2_KEY_RE = re.compile(r"^table\.Lighting_V2\[(\d+)\]\[(\d+)\]\[(\d+)\]\.(.+)$")
_LIGHTING_V1_KEY_RE = re.compile(r"^table\.Lighting\[(\d+)\]\[(\d+)\]\.(.+)$")
_LIGHTING_SCHEME_KEY_RE = re.compile(r"^table\.LightingScheme\[(\d+)\]\[(\d+)\]\.(LightingMode|Mode)$")

_BRIGHTNESS_FIELD_CANDIDATES = (
    "MiddleLight[0].Light",
    "NearLight[0].Light",
    "FarLight[0].Light",
    "Correction",
)

_SNAPSHOT_POLL_INTERVAL_SEC = 0.5
_SNAPSHOT_IDLE_TIMEOUT_SEC = 15.0


@dataclass
class CameraColorConfig:
    wb_style: str = "Manual"  # "Auto", "Manual", "Custom", "Sunny", "Incandescent"
    gain_red: int = 50        # 0 - 100
    gain_blue: int = 50       # 0 - 100
    gain_green: int = 50      # 0 - 100
    brightness: int = 50      # 0 - 100
    contrast: int = 50        # 0 - 100
    saturation: int = 50      # 0 - 100
    sharpness: int = 50       # 0 - 100


@dataclass
class CameraExposureConfig:
    mode: str = "Manual"     # "Auto", "Manual"
    shutter: str = "1/100"   # "1/25", "1/50", "1/100", "1/250", "1/500", "1/1000"
    gain_max: int = 50       # 0 - 100
    anti_flicker: str = "50Hz"  # "50Hz", "60Hz", "Outdoor"


@dataclass
class CameraLightConfig:
    mode: str = "Off"        # "Manual", "Off", "Auto"
    brightness: int = 100    # 0 - 100
    is_flashing: bool = False
    backend: str = "unknown"  # "lighting_v2", "lighting_v1", "coaxial", "mock", "unknown"
    last_error: str | None = None


@dataclass
class CameraState:
    camera_id: str
    ip: str
    online: bool = False
    color: CameraColorConfig = field(default_factory=CameraColorConfig)
    exposure: CameraExposureConfig = field(default_factory=CameraExposureConfig)
    light: CameraLightConfig = field(default_factory=CameraLightConfig)
    last_seen: float = 0.0
    error: str | None = None


@dataclass
class SnapshotCacheEntry:
    jpeg: bytes | None = None
    seq: int = 0
    captured_at: float = 0.0
    last_requested_at: float = 0.0
    error: str | None = None
    consecutive_failures: int = 0
    stale: bool = False


def _parse_dahua_response(text: str) -> dict[str, str]:
    """Parse key=value pairs from Dahua CGI responses."""
    result = {}
    for line in text.splitlines():
        line = line.strip()
        if "=" in line and not line.startswith("#"):
            k, v = line.split("=", 1)
            result[k.strip()] = v.strip()
    return result


class DahuaController:
    """Controls Dahua IP cameras via HTTP Digest CGI endpoints."""

    def __init__(
        self,
        user: str = "admin",
        password: str = "",
        timeout: float = 2.0,
        mock_mode: bool = False,
        snapshot_poll_interval: float = _SNAPSHOT_POLL_INTERVAL_SEC,
        snapshot_idle_timeout: float = _SNAPSHOT_IDLE_TIMEOUT_SEC,
    ):
        self.user = user
        self.password = password
        self.timeout = timeout
        self.mock_mode = mock_mode
        self.snapshot_poll_interval = snapshot_poll_interval
        self.snapshot_idle_timeout = snapshot_idle_timeout

        self._states: dict[str, CameraState] = {}
        self._lock = threading.Lock()
        self._shutdown = threading.Event()

        # Per-camera HTTP sessions (reuses TCP connections & Digest auth nonces)
        self._cgi_sessions: dict[str, Any] = {}
        self._cgi_locks: dict[str, threading.Lock] = {}
        self._snapshot_sessions: dict[str, Any] = {}

        # Per-camera lighting backend discovery cache & flash cancellation
        self._lighting_caps: dict[str, dict[str, Any]] = {}
        self._flash_threads: dict[str, threading.Thread] = {}
        self._flash_cancels: dict[str, threading.Event] = {}

        # Per-camera snapshot cache & background pollers
        self._snapshot_cache: dict[str, SnapshotCacheEntry] = {}
        self._snapshot_pollers: dict[str, threading.Thread] = {}
        self._snapshot_lock = threading.Lock()

    def register_camera(self, camera_id: str, ip: str) -> CameraState:
        with self._lock:
            if camera_id not in self._states:
                state = CameraState(camera_id=camera_id, ip=ip)
                if self.mock_mode:
                    state.light.backend = "mock"
                self._states[camera_id] = state
            return self._states[camera_id]

    def get_state(self, camera_id: str) -> CameraState | None:
        with self._lock:
            return self._states.get(camera_id)

    def get_all_states(self) -> dict[str, CameraState]:
        with self._lock:
            return dict(self._states)

    def close(self) -> None:
        """Stop background pollers/flashes and close HTTP sessions."""
        self._shutdown.set()
        for cancel in list(self._flash_cancels.values()):
            cancel.set()
        for sess in list(self._cgi_sessions.values()) + list(self._snapshot_sessions.values()):
            try:
                sess.close()
            except Exception:
                pass
        self._cgi_sessions.clear()
        self._snapshot_sessions.clear()

    # ------------------------------------------------------------------
    # HTTP session helpers
    # ------------------------------------------------------------------

    def _build_session(self) -> Any:
        sess = requests.Session()
        sess.auth = HTTPDigestAuth(self.user, self.password)
        if HTTPAdapter is not None:
            adapter = HTTPAdapter(pool_connections=1, pool_maxsize=2)
            sess.mount("http://", adapter)
            sess.mount("https://", adapter)
        return sess

    def _get_cgi_session(self, ip: str) -> tuple[Any, threading.Lock]:
        with self._lock:
            sess = self._cgi_sessions.get(ip)
            if sess is None:
                sess = self._build_session()
                self._cgi_sessions[ip] = sess
            lock = self._cgi_locks.get(ip)
            if lock is None:
                lock = threading.Lock()
                self._cgi_locks[ip] = lock
            return sess, lock

    def _get_snapshot_session(self, ip: str) -> Any:
        with self._lock:
            sess = self._snapshot_sessions.get(ip)
            if sess is None:
                sess = self._build_session()
                self._snapshot_sessions[ip] = sess
            return sess

    def _cgi_request(
        self,
        ip: str,
        script: str,
        params: dict[str, Any],
        method: str = "GET",
    ) -> tuple[bool, str]:
        if self.mock_mode:
            return True, "OK"
        if not requests:
            return False, "requests library not installed"

        url = f"http://{ip}/cgi-bin/{script}"
        sess, ip_lock = self._get_cgi_session(ip)
        try:
            with ip_lock:
                if method.upper() == "GET":
                    resp = sess.get(url, params=params, timeout=self.timeout)
                else:
                    resp = sess.post(url, data=params, timeout=self.timeout)
            if resp.status_code == 200:
                if resp.text.strip().lower().startswith("error"):
                    return False, resp.text
                return True, resp.text
            return False, f"HTTP {resp.status_code}: {resp.text[:100]}"
        except Exception as exc:
            return False, str(exc)

    # ------------------------------------------------------------------
    # Color & White Balance
    # ------------------------------------------------------------------

    def get_color_config(self, camera_id: str) -> CameraColorConfig:
        state = self.get_state(camera_id)
        if not state:
            return CameraColorConfig()
        if self.mock_mode:
            return state.color

        parsed_configs = {}
        errors = []
        for name in ("VideoInColor", "VideoInWhiteBalance", "VideoInSharpness"):
            ok, text = self._cgi_request(state.ip, "configManager.cgi", {
                "action": "getConfig",
                "name": name,
            })
            if ok:
                parsed_configs[name] = _parse_dahua_response(text)
            else:
                errors.append(f"{name}: {text.strip()}")
        if errors:
            state.online = False
            state.error = "; ".join(errors)
            return state.color

        color = parsed_configs["VideoInColor"]
        wb = parsed_configs["VideoInWhiteBalance"]
        sharpness = parsed_configs["VideoInSharpness"]
        try:
            state.color = CameraColorConfig(
                wb_style=wb.get("table.VideoInWhiteBalance[0][0].Mode", state.color.wb_style),
                gain_red=int(wb.get("table.VideoInWhiteBalance[0][0].GainRed", state.color.gain_red)),
                gain_blue=int(wb.get("table.VideoInWhiteBalance[0][0].GainBlue", state.color.gain_blue)),
                gain_green=int(wb.get("table.VideoInWhiteBalance[0][0].GainGreen", state.color.gain_green)),
                brightness=int(color.get("table.VideoInColor[0][0].Brightness", state.color.brightness)),
                contrast=int(color.get("table.VideoInColor[0][0].Contrast", state.color.contrast)),
                saturation=int(color.get("table.VideoInColor[0][0].Saturation", state.color.saturation)),
                sharpness=int(sharpness.get("table.VideoInSharpness[0][0].Sharpness", state.color.sharpness)),
            )
        except ValueError as exc:
            state.error = f"Invalid colour config response: {exc}"
        else:
            state.online = True
            state.last_seen = time.time()
            state.error = None
        return state.color

    def set_white_balance(
        self,
        camera_id: str,
        style: str = "Manual",
        gain_red: int | None = None,
        gain_blue: int | None = None,
        gain_green: int | None = None,
    ) -> tuple[bool, str]:
        state = self.get_state(camera_id)
        if not state:
            return False, f"Unknown camera {camera_id}"

        red = max(0, min(100, gain_red if gain_red is not None else state.color.gain_red))
        blue = max(0, min(100, gain_blue if gain_blue is not None else state.color.gain_blue))
        green = max(0, min(100, gain_green if gain_green is not None else state.color.gain_green))
        if self.mock_mode:
            state.color.wb_style = style
            state.color.gain_red = red
            state.color.gain_blue = blue
            state.color.gain_green = green
            return True, "OK"

        params = {
            "action": "setConfig",
            "VideoInWhiteBalance[0][0].Mode": style,
        }
        if style in ("Manual", "Custom"):
            params["VideoInWhiteBalance[0][0].GainRed"] = red
            params["VideoInWhiteBalance[0][0].GainBlue"] = blue
            params["VideoInWhiteBalance[0][0].GainGreen"] = green

        ok, text = self._cgi_request(state.ip, "configManager.cgi", params)
        if not ok:
            state.error = text
            return False, text

        actual = self.get_color_config(camera_id)
        if state.error:
            return False, state.error
        mismatches = []
        if actual.wb_style != style:
            mismatches.append(f"mode={actual.wb_style!r}")
        if style in ("Manual", "Custom"):
            for name, expected in (("gain_red", red), ("gain_blue", blue), ("gain_green", green)):
                value = getattr(actual, name)
                if value != expected:
                    mismatches.append(f"{name}={value}")
        if mismatches:
            message = f"White balance readback mismatch: {', '.join(mismatches)}"
            state.error = message
            return False, message
        return True, "OK"

    def set_picture(
        self,
        camera_id: str,
        brightness: int | None = None,
        contrast: int | None = None,
        saturation: int | None = None,
        sharpness: int | None = None,
    ) -> tuple[bool, str]:
        state = self.get_state(camera_id)
        if not state:
            return False, f"Unknown camera {camera_id}"

        requested = {
            "brightness": max(0, min(100, brightness)) if brightness is not None else None,
            "contrast": max(0, min(100, contrast)) if contrast is not None else None,
            "saturation": max(0, min(100, saturation)) if saturation is not None else None,
            "sharpness": max(0, min(100, sharpness)) if sharpness is not None else None,
        }
        if self.mock_mode:
            for name, value in requested.items():
                if value is not None:
                    setattr(state.color, name, value)
            return True, "OK"

        params = {"action": "setConfig"}
        for name in ("brightness", "contrast", "saturation"):
            value = requested[name]
            if value is not None:
                params[f"VideoInColor[0][0].{name.capitalize()}"] = value
        if requested["sharpness"] is not None:
            params["VideoInSharpness[0][0].Sharpness"] = requested["sharpness"]

        ok, text = self._cgi_request(state.ip, "configManager.cgi", params)
        if not ok:
            state.error = text
            return False, text

        actual = self.get_color_config(camera_id)
        if state.error:
            return False, state.error
        mismatches = [
            f"{name}={getattr(actual, name)}"
            for name, expected in requested.items()
            if expected is not None and getattr(actual, name) != expected
        ]
        if mismatches:
            message = f"Picture readback mismatch: {', '.join(mismatches)}"
            state.error = message
            return False, message
        return True, "OK"

    # ------------------------------------------------------------------
    # Exposure
    # ------------------------------------------------------------------

    def get_exposure_config(self, camera_id: str) -> CameraExposureConfig:
        state = self.get_state(camera_id)
        if not state:
            return CameraExposureConfig()
        if self.mock_mode:
            return state.exposure

        ok, text = self._cgi_request(state.ip, "configManager.cgi", {
            "action": "getConfig",
            "name": "VideoInExposure",
        })
        if not ok:
            state.online = False
            state.error = text
            return state.exposure

        parsed = _parse_dahua_response(text)
        raw_mode = parsed.get("table.VideoInExposure[0][0].Mode", state.exposure.mode)
        try:
            speed = int(parsed.get("table.VideoInExposure[0][0].Speed", "0"))
            gain_max = int(parsed.get("table.VideoInExposure[0][0].GainMax", state.exposure.gain_max))
            state.exposure = CameraExposureConfig(
                mode={"0": "Auto", "1": "Manual"}.get(raw_mode, raw_mode),
                shutter=f"1/{speed}" if speed > 0 else state.exposure.shutter,
                gain_max=gain_max,
                anti_flicker=state.exposure.anti_flicker,
            )
        except ValueError as exc:
            state.error = f"Invalid exposure config response: {exc}"
        else:
            state.online = True
            state.last_seen = time.time()
            state.error = None
        return state.exposure

    def set_exposure(
        self,
        camera_id: str,
        mode: str = "Manual",
        shutter: str | None = None,
        gain_max: int | None = None,
    ) -> tuple[bool, str]:
        state = self.get_state(camera_id)
        if not state:
            return False, f"Unknown camera {camera_id}"
        if mode not in ("Auto", "Manual"):
            return False, f"Unsupported exposure mode {mode!r}"

        requested_shutter = shutter or state.exposure.shutter
        speed = 0
        if mode == "Manual":
            try:
                numerator, denominator = requested_shutter.split("/", 1)
                if int(numerator) != 1:
                    raise ValueError
                speed = int(denominator)
                if speed <= 0:
                    raise ValueError
            except ValueError:
                message = f"Invalid shutter {requested_shutter!r}; expected 1/N"
                state.error = message
                return False, message
            requested_shutter = f"1/{speed}"
        gain = max(0, min(100, gain_max if gain_max is not None else state.exposure.gain_max))

        if self.mock_mode:
            state.exposure.mode = mode
            state.exposure.shutter = requested_shutter
            state.exposure.gain_max = gain
            return True, "OK"

        params = {
            "action": "setConfig",
            "VideoInExposure[0][0].Mode": 0 if mode == "Auto" else 1,
            "VideoInExposure[0][0].Speed": speed,
        }
        if gain_max is not None:
            params["VideoInExposure[0][0].GainMax"] = gain

        ok, text = self._cgi_request(state.ip, "configManager.cgi", params)
        if not ok:
            state.error = text
            return False, text

        actual = self.get_exposure_config(camera_id)
        if state.error:
            return False, state.error
        mismatches = []
        if actual.mode != mode:
            mismatches.append(f"mode={actual.mode!r}")
        if mode == "Manual" and actual.shutter != requested_shutter:
            mismatches.append(f"shutter={actual.shutter!r}")
        if gain_max is not None and actual.gain_max != gain:
            mismatches.append(f"gain_max={actual.gain_max}")
        if mismatches:
            message = f"Exposure readback mismatch: {', '.join(mismatches)}"
            state.error = message
            return False, message
        return True, "OK"

    # ------------------------------------------------------------------
    # Lighting Auto-Discovery & Hardware Identification Flash
    # ------------------------------------------------------------------

    def detect_lighting_backend(self, camera_id: str, force: bool = False) -> dict[str, Any]:
        """Probe the camera's CGI lighting schema and cache the detected backend.

        Detection order:
        1. ``Lighting_V2`` (+ optional ``LightingScheme``) — modern Dahua Dual-Light / Full-Color
        2. ``Lighting`` (v1) — classic Dahua illuminator schema
        3. ``coaxial`` — ``CoaxialControlIO.cgi`` (TiOC active-deterrence white light)
        """
        state = self.get_state(camera_id)
        if not state:
            return {"backend": "unknown"}
        if self.mock_mode:
            cap = {"backend": "mock"}
            state.light.backend = "mock"
            return cap
        if not force and camera_id in self._lighting_caps:
            return self._lighting_caps[camera_id]

        # 1. Try Lighting_V2
        ok_v2, text_v2 = self._cgi_request(state.ip, "configManager.cgi", {
            "action": "getConfig",
            "name": "Lighting_V2",
        })
        if ok_v2:
            parsed = _parse_dahua_response(text_v2)
            groups: dict[tuple[int, int, int], set[str]] = {}
            for key in parsed:
                m = _LIGHTING_V2_KEY_RE.match(key)
                if m:
                    ch, prof, light_idx, field_name = (
                        int(m.group(1)),
                        int(m.group(2)),
                        int(m.group(3)),
                        m.group(4),
                    )
                    groups.setdefault((ch, prof, light_idx), set()).add(field_name)
            if groups:
                # Prefer channel 0, profile 0 (or lowest), light_idx 1 (WhiteLight) else 0
                ch0_profs = sorted({p for (c, p, _) in groups if c == 0})
                chosen_ch = 0 if ch0_profs else sorted({c for (c, _, _) in groups})[0]
                avail_profs = sorted({p for (c, p, _) in groups if c == chosen_ch})
                chosen_prof = 0 if 0 in avail_profs else avail_profs[0]
                avail_lights = sorted({l for (c, p, l) in groups if c == chosen_ch and p == chosen_prof})
                chosen_light = 1 if 1 in avail_lights else avail_lights[0]
                fields = groups[(chosen_ch, chosen_prof, chosen_light)]
                brightness_fields = [f for f in _BRIGHTNESS_FIELD_CANDIDATES if f in fields]
                if not brightness_fields:
                    brightness_fields = ["MiddleLight[0].Light", "Correction"]

                # Optionally check LightingScheme (field is LightingMode on -IL models, Mode on older)
                scheme_key: str | None = None
                scheme_field: str | None = None
                scheme_orig: str | None = None
                ok_sc, text_sc = self._cgi_request(state.ip, "configManager.cgi", {
                    "action": "getConfig",
                    "name": "LightingScheme",
                })
                if ok_sc:
                    parsed_sc = _parse_dahua_response(text_sc)
                    for sk, sv in parsed_sc.items():
                        ms = _LIGHTING_SCHEME_KEY_RE.match(sk)
                        if ms and int(ms.group(1)) == chosen_ch and int(ms.group(2)) == chosen_prof:
                            scheme_field = ms.group(3)
                            scheme_key = f"LightingScheme[{chosen_ch}][{chosen_prof}].{scheme_field}"
                            scheme_orig = sv
                            break

                cap = {
                    "backend": "lighting_v2",
                    "prefix": f"Lighting_V2[{chosen_ch}][{chosen_prof}][{chosen_light}]",
                    "config_name": "Lighting_V2",
                    "brightness_fields": brightness_fields,
                    "scheme_key": scheme_key,
                    "scheme_field": scheme_field,
                    "scheme_orig": scheme_orig,
                    "scheme_white_value": "WhiteMode" if scheme_field == "LightingMode" else "WhiteLight",
                }
                self._lighting_caps[camera_id] = cap
                state.light.backend = "lighting_v2"
                return cap

        # 2. Try Lighting (v1)
        ok_v1, text_v1 = self._cgi_request(state.ip, "configManager.cgi", {
            "action": "getConfig",
            "name": "Lighting",
        })
        if ok_v1:
            parsed = _parse_dahua_response(text_v1)
            groups_v1: dict[tuple[int, int], set[str]] = {}
            for key in parsed:
                m = _LIGHTING_V1_KEY_RE.match(key)
                if m:
                    ch, prof, field_name = int(m.group(1)), int(m.group(2)), m.group(3)
                    groups_v1.setdefault((ch, prof), set()).add(field_name)
            if groups_v1:
                chosen_ch, chosen_prof = (0, 0) if (0, 0) in groups_v1 else sorted(groups_v1)[0]
                fields = groups_v1[(chosen_ch, chosen_prof)]
                brightness_fields = [f for f in _BRIGHTNESS_FIELD_CANDIDATES if f in fields]
                if not brightness_fields:
                    brightness_fields = ["Correction"]
                cap = {
                    "backend": "lighting_v1",
                    "prefix": f"Lighting[{chosen_ch}][{chosen_prof}]",
                    "config_name": "Lighting",
                    "brightness_fields": brightness_fields,
                }
                self._lighting_caps[camera_id] = cap
                state.light.backend = "lighting_v1"
                return cap

        # 3. Fallback to CoaxialControlIO (TiOC white warning light)
        cap = {"backend": "coaxial"}
        self._lighting_caps[camera_id] = cap
        state.light.backend = "coaxial"
        return cap

    def _apply_lighting_cap(
        self,
        state: CameraState,
        cap: dict[str, Any],
        mode: str,
        brightness: int,
        restore_scheme: bool = True,
    ) -> tuple[bool, str]:
        backend = cap.get("backend")

        if backend in ("lighting_v2", "lighting_v1"):
            prefix = cap["prefix"]
            scheme_key = cap.get("scheme_key")
            is_on = mode == "Manual" and brightness > 0

            # Step 1 (ON): Switch LightingScheme to WhiteMode/WhiteLight in a
            # separate setConfig call first (required on Dahua -IL cameras so
            # subsequent Lighting_V2[...][1] updates are not ignored).
            if is_on and scheme_key and not cap.get("_scheme_active"):
                white_val = cap.get("scheme_white_value", "WhiteMode")
                ok_sc, _ = self._cgi_request(state.ip, "configManager.cgi", {
                    "action": "setConfig",
                    scheme_key: white_val,
                })
                if not ok_sc and white_val == "WhiteMode":
                    ok_sc, _ = self._cgi_request(state.ip, "configManager.cgi", {
                        "action": "setConfig",
                        scheme_key: "WhiteLight",
                    })
                    if ok_sc:
                        cap["scheme_white_value"] = "WhiteLight"
                if ok_sc:
                    cap["_scheme_active"] = True

            # Step 2: Apply Lighting_V2 / Lighting mode & brightness.
            params: dict[str, Any] = {
                "action": "setConfig",
                f"{prefix}.Mode": mode,
            }
            for bf in cap.get("brightness_fields", ("Correction",)):
                params[f"{prefix}.{bf}"] = brightness

            ok, text = self._cgi_request(state.ip, "configManager.cgi", params)
            if not ok:
                return False, f"{backend} setConfig({mode}) failed: {text.strip()}"

            # Readback verification
            ok_rb, text_rb = self._cgi_request(state.ip, "configManager.cgi", {
                "action": "getConfig",
                "name": cap["config_name"],
            })
            if ok_rb:
                parsed = _parse_dahua_response(text_rb)
                actual_mode = parsed.get(f"table.{prefix}.Mode")
                if actual_mode is not None and actual_mode != mode:
                    return False, f"{backend} readback mismatch: mode={actual_mode!r} (expected {mode!r})"

            # Step 3 (OFF): Restore original LightingScheme once finished.
            if not is_on and restore_scheme and scheme_key and cap.get("scheme_orig"):
                self._cgi_request(state.ip, "configManager.cgi", {
                    "action": "setConfig",
                    scheme_key: cap["scheme_orig"],
                })
                cap["_scheme_active"] = False
            return True, "OK"

        if backend == "coaxial":
            io_val = 1 if mode == "Manual" and brightness > 0 else 0
            ok, text = self._cgi_request(state.ip, "CoaxialControlIO.cgi", {
                "action": "control",
                "channel": 1,
                "info[0].Type": 1,
                "info[0].IO": io_val,
            })
            if not ok:
                return False, f"coaxial control failed: {text.strip()}"
            return True, "OK"

        return False, f"Unsupported lighting backend: {backend!r}"

    def set_lighting(
        self,
        camera_id: str,
        mode: str = "Manual",
        brightness: int = 100,
        restore_scheme: bool = True,
    ) -> tuple[bool, str]:
        state = self.get_state(camera_id)
        if not state:
            return False, f"Unknown camera {camera_id}"

        clamped_brightness = max(0, min(100, int(brightness)))
        if self.mock_mode:
            state.light.mode = mode
            state.light.brightness = clamped_brightness
            state.light.backend = "mock"
            state.light.last_error = None
            return True, "OK"

        cap = self.detect_lighting_backend(camera_id)
        ok, msg = self._apply_lighting_cap(
            state, cap, mode, clamped_brightness, restore_scheme=restore_scheme
        )

        # If a detected config backend failed, try coaxial as last-resort fallback
        if not ok and cap.get("backend") != "coaxial":
            coax_cap = {"backend": "coaxial"}
            ok_coax, msg_coax = self._apply_lighting_cap(state, coax_cap, mode, clamped_brightness)
            if ok_coax:
                self._lighting_caps[camera_id] = coax_cap
                state.light.backend = "coaxial"
                ok, msg = True, "OK"
            else:
                msg = f"{msg}; fallback {msg_coax}"

        if ok:
            state.light.mode = mode
            state.light.brightness = clamped_brightness
            state.light.last_error = None
            state.online = True
            state.last_seen = time.time()
            return True, "OK"

        state.light.last_error = msg
        state.error = msg
        return False, msg

    def _cancel_active_flash(self, camera_id: str) -> None:
        ev = self._flash_cancels.get(camera_id)
        if ev is not None:
            ev.set()
        th = self._flash_threads.get(camera_id)
        if th is not None and th.is_alive() and th is not threading.current_thread():
            th.join(timeout=1.0)

    def wait_for_flash(self, camera_id: str, timeout: float = 10.0) -> None:
        th = self._flash_threads.get(camera_id)
        if th is not None and th.is_alive():
            th.join(timeout=timeout)

    def flash_camera_light(
        self,
        camera_id: str,
        duration_sec: float = 3.0,
        pulses: int = 3,
    ) -> bool:
        """Flash or pulse the camera's light to identify its physical unit.

        Performs the first ON command synchronously so CGI/network errors are
        reported immediately via ``False`` and ``state.light.last_error``.
        """
        state = self.get_state(camera_id)
        if not state:
            return False

        self._cancel_active_flash(camera_id)

        pulses = max(1, int(pulses))
        half_cycle = max(0.05 if self.mock_mode else 0.45, duration_sec / (pulses * 2))

        ok, msg = self.set_lighting(camera_id, mode="Manual", brightness=100)
        if not ok:
            state.light.is_flashing = False
            state.light.last_error = msg
            return False

        cancel_ev = threading.Event()
        self._flash_cancels[camera_id] = cancel_ev
        state.light.is_flashing = True

        def _worker() -> None:
            try:
                # First pulse is already ON; wait then turn OFF (keep scheme active between pulses)
                if not cancel_ev.wait(half_cycle):
                    self.set_lighting(camera_id, mode="Off", brightness=0, restore_scheme=False)
                if cancel_ev.wait(half_cycle):
                    return

                for _ in range(pulses - 1):
                    if cancel_ev.is_set() or self._shutdown.is_set():
                        break
                    self.set_lighting(camera_id, mode="Manual", brightness=100, restore_scheme=False)
                    if cancel_ev.wait(half_cycle):
                        break
                    self.set_lighting(camera_id, mode="Off", brightness=0, restore_scheme=False)
                    if cancel_ev.wait(half_cycle):
                        break
            finally:
                self.set_lighting(camera_id, mode="Off", brightness=0, restore_scheme=True)
                state.light.is_flashing = False

        thread = threading.Thread(target=_worker, name=f"flash-{camera_id}", daemon=True)
        self._flash_threads[camera_id] = thread
        thread.start()
        return True

    def flash_camera_pair(
        self,
        cam_a: str,
        cam_b: str,
        duration_sec: float = 4.0,
        pulses: int = 4,
        mode: str = "simultaneous",
    ) -> dict[str, Any]:
        """Flash a pair of cameras simultaneously or alternately to guide physical measurement."""
        state_a = self.get_state(cam_a)
        state_b = self.get_state(cam_b)
        if not state_a or not state_b:
            missing = [cid for cid, st in ((cam_a, state_a), (cam_b, state_b)) if not st]
            return {
                "ok": False,
                "mode": mode,
                "message": f"Unknown camera(s): {', '.join(missing)}",
            }

        if mode == "simultaneous":
            ok_a = self.flash_camera_light(cam_a, duration_sec=duration_sec, pulses=pulses)
            ok_b = self.flash_camera_light(cam_b, duration_sec=duration_sec, pulses=pulses)
            return {
                "ok": ok_a and ok_b,
                "mode": mode,
                "cam_a": {"camera_id": cam_a, "ok": ok_a, "backend": state_a.light.backend, "error": state_a.light.last_error},
                "cam_b": {"camera_id": cam_b, "ok": ok_b, "backend": state_b.light.backend, "error": state_b.light.last_error},
                "message": "OK" if (ok_a and ok_b) else "; ".join(
                    err for err in (state_a.light.last_error, state_b.light.last_error) if err
                ) or "Flash failed",
            }

        # Alternating mode: A ON / B OFF -> A OFF / B ON
        self._cancel_active_flash(cam_a)
        self._cancel_active_flash(cam_b)

        pulses = max(1, int(pulses))
        half_cycle = max(0.05 if self.mock_mode else 0.5, duration_sec / (pulses * 2))

        ok_a, msg_a = self.set_lighting(cam_a, mode="Manual", brightness=100)
        ok_b_off, msg_b = self.set_lighting(cam_b, mode="Off", brightness=0)
        if not ok_a and not ok_b_off:
            return {
                "ok": False,
                "mode": mode,
                "cam_a": {"camera_id": cam_a, "ok": ok_a, "backend": state_a.light.backend, "error": msg_a},
                "cam_b": {"camera_id": cam_b, "ok": ok_b_off, "backend": state_b.light.backend, "error": msg_b},
                "message": f"{cam_a}: {msg_a}; {cam_b}: {msg_b}",
            }

        cancel_ev = threading.Event()
        self._flash_cancels[cam_a] = cancel_ev
        self._flash_cancels[cam_b] = cancel_ev
        state_a.light.is_flashing = True
        state_b.light.is_flashing = True

        def _alt_worker() -> None:
            try:
                for i in range(pulses):
                    if cancel_ev.is_set() or self._shutdown.is_set():
                        break
                    if i > 0:
                        self.set_lighting(cam_b, mode="Off", brightness=0, restore_scheme=False)
                        self.set_lighting(cam_a, mode="Manual", brightness=100, restore_scheme=False)
                    if cancel_ev.wait(half_cycle):
                        break
                    self.set_lighting(cam_a, mode="Off", brightness=0, restore_scheme=False)
                    self.set_lighting(cam_b, mode="Manual", brightness=100, restore_scheme=False)
                    if cancel_ev.wait(half_cycle):
                        break
            finally:
                self.set_lighting(cam_a, mode="Off", brightness=0, restore_scheme=True)
                self.set_lighting(cam_b, mode="Off", brightness=0, restore_scheme=True)
                state_a.light.is_flashing = False
                state_b.light.is_flashing = False

        thread = threading.Thread(target=_alt_worker, name=f"flash-pair-{cam_a}-{cam_b}", daemon=True)
        self._flash_threads[cam_a] = thread
        self._flash_threads[cam_b] = thread
        thread.start()
        return {
            "ok": ok_a and ok_b_off,
            "mode": mode,
            "cam_a": {"camera_id": cam_a, "ok": ok_a, "backend": state_a.light.backend, "error": state_a.light.last_error},
            "cam_b": {"camera_id": cam_b, "ok": ok_b_off, "backend": state_b.light.backend, "error": state_b.light.last_error},
            "message": "OK" if (ok_a and ok_b_off) else (state_a.light.last_error or state_b.light.last_error or "Partial failure"),
        }

    # ------------------------------------------------------------------
    # Batch Operations
    # ------------------------------------------------------------------

    def batch_set_white_balance(
        self,
        camera_ids: list[str],
        style: str = "Manual",
        gain_red: int = 50,
        gain_blue: int = 50,
        gain_green: int = 50,
    ) -> dict[str, tuple[bool, str]]:
        results = {}
        threads = []
        for cid in camera_ids:
            def _set(c=cid):
                results[c] = self.set_white_balance(c, style, gain_red, gain_blue, gain_green)
            t = threading.Thread(target=_set, daemon=True)
            t.start()
            threads.append(t)
        for t in threads:
            t.join(timeout=self.timeout * 2)
        return results

    def batch_set_picture(
        self,
        camera_ids: list[str],
        brightness: int | None = None,
        contrast: int | None = None,
        saturation: int | None = None,
        sharpness: int | None = None,
    ) -> dict[str, tuple[bool, str]]:
        results = {}
        threads = []
        for cid in camera_ids:
            def _set(c=cid):
                results[c] = self.set_picture(c, brightness, contrast, saturation, sharpness)
            t = threading.Thread(target=_set, daemon=True)
            t.start()
            threads.append(t)
        for t in threads:
            t.join(timeout=self.timeout * 2)
        return results

    def batch_set_exposure(
        self,
        camera_ids: list[str],
        mode: str = "Manual",
        shutter: str = "1/100",
        gain_max: int = 50,
    ) -> dict[str, tuple[bool, str]]:
        results = {}
        threads = []
        for cid in camera_ids:
            def _set(c=cid):
                results[c] = self.set_exposure(c, mode, shutter, gain_max)
            t = threading.Thread(target=_set, daemon=True)
            t.start()
            threads.append(t)
        for t in threads:
            t.join(timeout=self.timeout * 2)
        return results

    # ------------------------------------------------------------------
    # Snapshot / Live Preview (Pooled Sessions + Background Cache)
    # ------------------------------------------------------------------

    def _fetch_live_snapshot(self, camera_id: str, subtype: int = 1) -> tuple[bytes | None, str | None]:
        state = self.get_state(camera_id)
        if not state:
            return None, f"Unknown camera {camera_id}"
        if not requests:
            return None, "requests library not installed"

        url = f"http://{state.ip}/cgi-bin/snapshot.cgi"
        sess = self._get_snapshot_session(state.ip)
        try:
            resp = sess.get(
                url,
                params={"channel": 1, "subtype": subtype},
                timeout=self.timeout,
            )
            if resp.status_code == 200 and resp.content.startswith(b"\xff\xd8"):
                state.online = True
                state.last_seen = time.time()
                return resp.content, None
            err = f"HTTP {resp.status_code}"
            state.error = err
            return None, err
        except Exception as exc:
            err = str(exc)
            state.error = err
            state.online = False
            return None, err

    def _update_snapshot_entry(self, camera_id: str, subtype: int = 1) -> SnapshotCacheEntry:
        jpeg, err = self._fetch_live_snapshot(camera_id, subtype=subtype)
        with self._snapshot_lock:
            entry = self._snapshot_cache.setdefault(camera_id, SnapshotCacheEntry())
            if jpeg is not None:
                entry.jpeg = jpeg
                entry.seq += 1
                entry.captured_at = time.time()
                entry.error = None
                entry.consecutive_failures = 0
                entry.stale = False
            else:
                entry.consecutive_failures += 1
                entry.error = err
                entry.stale = True
            return entry

    def _ensure_snapshot_poller(self, camera_id: str, subtype: int = 1) -> None:
        with self._snapshot_lock:
            existing = self._snapshot_pollers.get(camera_id)
            if existing is not None and existing.is_alive():
                return

            def _poller() -> None:
                while not self._shutdown.is_set():
                    with self._snapshot_lock:
                        entry = self._snapshot_cache.get(camera_id)
                        if entry is None:
                            return
                        idle = time.monotonic() - entry.last_requested_at
                        failures = entry.consecutive_failures
                    if idle > self.snapshot_idle_timeout:
                        return
                    t0 = time.monotonic()
                    self._update_snapshot_entry(camera_id, subtype=subtype)
                    elapsed = time.monotonic() - t0
                    backoff = min(3.0, self.snapshot_poll_interval * max(1, failures))
                    wait_s = max(0.05, backoff - elapsed)
                    if self._shutdown.wait(wait_s):
                        return

            th = threading.Thread(target=_poller, name=f"snap-{camera_id}", daemon=True)
            self._snapshot_pollers[camera_id] = th
            th.start()

    def get_snapshot_cached(
        self,
        camera_id: str,
        subtype: int = 1,
    ) -> tuple[bytes | None, dict[str, Any]]:
        """Return the latest cached JPEG and metadata without blocking on camera I/O."""
        state = self.get_state(camera_id)
        if not state:
            jpeg = self._generate_mock_frame("unknown", "0.0.0.0")
            return jpeg, {"seq": 0, "captured_at": time.time(), "stale": True, "error": "Unknown camera"}

        if self.mock_mode:
            jpeg = self._generate_mock_frame(
                camera_id,
                state.ip,
                color=state.color,
                exposure=state.exposure,
                is_flashing=state.light.is_flashing,
            )
            with self._snapshot_lock:
                entry = self._snapshot_cache.setdefault(camera_id, SnapshotCacheEntry())
                entry.jpeg = jpeg
                entry.seq += 1
                entry.captured_at = time.time()
                entry.stale = False
                entry.error = None
                return jpeg, {
                    "seq": entry.seq,
                    "captured_at": entry.captured_at,
                    "stale": False,
                    "error": None,
                }

        with self._snapshot_lock:
            entry = self._snapshot_cache.setdefault(camera_id, SnapshotCacheEntry())
            entry.last_requested_at = time.monotonic()
            cold = entry.jpeg is None and entry.consecutive_failures == 0

        if cold:
            self._update_snapshot_entry(camera_id, subtype=subtype)

        self._ensure_snapshot_poller(camera_id, subtype=subtype)

        with self._snapshot_lock:
            entry = self._snapshot_cache[camera_id]
            age = (time.time() - entry.captured_at) if entry.captured_at > 0 else 999.0
            is_stale = entry.stale or (entry.jpeg is not None and age > max(2.5, self.snapshot_poll_interval * 5))
            return entry.jpeg, {
                "seq": entry.seq,
                "captured_at": entry.captured_at,
                "stale": is_stale,
                "error": entry.error,
            }

    def get_snapshot(self, camera_id: str, subtype: int = 1) -> bytes:
        """Fetch low-res JPEG snapshot from camera or generate mock test card."""
        state = self.get_state(camera_id)
        if not state:
            return self._generate_mock_frame("unknown", "0.0.0.0")

        if not self.mock_mode and requests:
            jpeg, _ = self._fetch_live_snapshot(camera_id, subtype=subtype)
            if jpeg is not None:
                return jpeg

        # Fallback to mock frame
        return self._generate_mock_frame(
            camera_id,
            state.ip,
            color=state.color,
            exposure=state.exposure,
            is_flashing=state.light.is_flashing,
        )

    def _generate_mock_frame(
        self,
        camera_id: str,
        ip: str,
        color: CameraColorConfig | None = None,
        exposure: CameraExposureConfig | None = None,
        is_flashing: bool = False,
        width: int = 480,
        height: int = 270,
    ) -> bytes:
        """Render a synthetic camera preview frame reflecting current settings."""
        color = color or CameraColorConfig()
        exposure = exposure or CameraExposureConfig()

        if Image is None:
            # Fallback 1x1 minimal JPEG
            return (
                b"\xff\xd8\xff\xe0\x00\x10JFIF\x00\x01\x01\x01\x00H\x00H\x00\x00"
                b"\xff\xdb\x00C\x00\x08\x06\x06\x07\x06\x05\x08\x07\x07\x07\t\t"
                b"\x08\n\x0c\x14\r\x0c\x0b\x0b\x0c\x19\x12\x13\x0f\x14\x1d\x1a"
                b"\x1f\x1e\x1d\x1a\x1c\x1c $.' \",#\x1c\x1c(7),01444\x1f'9=82<.342"
                b"\xff\xc0\x00\x0b\x08\x00\x01\x00\x01\x01\x01\x11\x00"
                b"\xff\xda\x00\x08\x01\x01\x00\x00?\x00\xbf\x00\xff\xd9"
            )

        # Base background color influenced by white balance tint & exposure
        exp_factor = 0.5 + (color.brightness / 100.0) * 0.8
        red_tint = int(30 * exp_factor * (color.gain_red / 50.0))
        blue_tint = int(35 * exp_factor * (color.gain_blue / 50.0))
        green_tint = int(32 * exp_factor * (color.gain_green / 50.0))

        if is_flashing:
            bg_color = (240, 240, 255)
        else:
            bg_color = (
                max(10, min(250, red_tint)),
                max(10, min(250, green_tint)),
                max(15, min(250, blue_tint)),
            )

        img = Image.new("RGB", (width, height), bg_color)
        draw = ImageDraw.Draw(img)

        grid_col = (60, 70, 85) if not is_flashing else (180, 180, 200)
        for x in range(0, width, 40):
            draw.line([(x, 0), (x, height)], fill=grid_col, width=1)
        for y in range(0, height, 40):
            draw.line([(0, y), (width, y)], fill=grid_col, width=1)

        bar_height = 24
        bar_colors = [
            (220, 220, 220), (220, 220, 30), (30, 220, 220), (30, 220, 30),
            (220, 30, 220), (220, 30, 30), (30, 30, 220), (20, 20, 20)
        ]
        bw = width // len(bar_colors)
        for i, c in enumerate(bar_colors):
            r = max(0, min(255, int(c[0] * (color.gain_red / 50.0) * exp_factor)))
            g = max(0, min(255, int(c[1] * (color.gain_green / 50.0) * exp_factor)))
            b = max(0, min(255, int(c[2] * (color.gain_blue / 50.0) * exp_factor)))
            draw.rectangle(
                [(i * bw, height - bar_height), ((i + 1) * bw, height)],
                fill=(r, g, b),
            )

        cx, cy = width // 2, height // 2 - 12
        r = 30
        draw.ellipse([(cx - r, cy - r), (cx + r, cy + r)], outline=(0, 230, 180), width=2)
        draw.line([(cx - r - 10, cy), (cx + r + 10, cy)], fill=(0, 230, 180), width=1)
        draw.line([(cx, cy - r - 10), (cx, cy + r + 10)], fill=(0, 230, 180), width=1)

        sec = time.time() % 60
        angle = (sec / 60.0) * 2 * math.pi - math.pi / 2
        tx = cx + int(math.cos(angle) * (r - 4))
        ty = cy + int(math.sin(angle) * (r - 4))
        draw.line([(cx, cy), (tx, ty)], fill=(255, 80, 80), width=2)

        header_text = f"[{camera_id.upper()}]  {ip}"
        draw.rectangle([(8, 8), (240, 32)], fill=(0, 0, 0))
        draw.text((14, 12), header_text, fill=(255, 255, 255))

        info_text = (
            f"WB: {color.wb_style} (R:{color.gain_red} B:{color.gain_blue}) | "
            f"EXP: {exposure.shutter} | {time.strftime('%H:%M:%S')}"
        )
        draw.rectangle([(8, height - bar_height - 24), (width - 8, height - bar_height - 4)], fill=(0, 0, 0))
        draw.text((14, height - bar_height - 20), info_text, fill=(0, 230, 180))

        if is_flashing:
            draw.rectangle([(width - 120, 8), (width - 8, 36)], fill=(255, 50, 50))
            draw.text((width - 110, 14), "⚡ FLASH ON", fill=(255, 255, 255))

        buf = io.BytesIO()
        img.save(buf, format="JPEG", quality=75)
        return buf.getvalue()
