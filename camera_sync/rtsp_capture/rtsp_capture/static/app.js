/* ==========================================================================
   4DGS Multi-Camera Capture Studio — Frontend Controller
   ========================================================================== */

const PREVIEW_MAX_IN_FLIGHT = 4;
const PREVIEW_TARGET_INTERVAL_MS = 500; // 2 FPS

const state = {
  telemetry: null,
  previewActive: true,
  previewLoops: {},      // cid -> { timerId, inFlight, etag, objectUrl, stale, capturedAt, error }
  previewQueue: [],      // cids waiting for a concurrency slot
  previewInFlight: 0,
  cameras: {},
  recording: false,
  scale: {
    open: false,
    data: null,
    activeIndex: 0,
  },
};

// Preset configurations
const PRESETS = {
  daylight: { wb_mode: 'Manual', red: 10, blue: 50, exp_mode: 'Manual', shutter: '1/100', gain: 50, brightness: 50, contrast: 50 },
  cool: { wb_mode: 'Manual', red: 5, blue: 60, exp_mode: 'Manual', shutter: '1/100', gain: 50, brightness: 50, contrast: 50 },
  warm: { wb_mode: 'Manual', red: 15, blue: 45, exp_mode: 'Manual', shutter: '1/100', gain: 50, brightness: 50, contrast: 50 },
  high_speed: { wb_mode: 'Manual', red: 10, blue: 50, exp_mode: 'Manual', shutter: '1/250', gain: 65, brightness: 55, contrast: 52 },
};

const REFERENCE_POINT_LABELS = {
  front_lens_center: 'center-to-center between front lenses',
  camera_body_center: 'center-to-center between camera bodies',
  tripod_mount: 'center-to-center between tripod mounting points',
};

// ==========================================================================
// Initialization
// ==========================================================================

document.addEventListener('DOMContentLoaded', () => {
  // Set default run name timestamp
  const d = new Date();
  const pad = (n) => String(n).padStart(2, '0');
  const ts = `${d.getFullYear()}${pad(d.getMonth() + 1)}${pad(d.getDate())}_${pad(d.getHours())}${pad(d.getMinutes())}${pad(d.getSeconds())}`;
  document.getElementById('session-name').value = `run_${ts}`;

  // Start telemetry event stream (SSE)
  connectEventStream();

  // Load rig-level scale calibration plan
  loadScaleCalibration();
});

// ==========================================================================
// Telemetry & Event Stream (SSE)
// ==========================================================================

function connectEventStream() {
  const evtSource = new EventSource('/api/events');

  evtSource.onmessage = (event) => {
    try {
      const data = JSON.parse(event.data);
      state.telemetry = data;
      renderTelemetry(data);
    } catch (err) {
      console.error('Failed to parse SSE event data', err);
    }
  };

  evtSource.onerror = () => {
    evtSource.close();
    setTimeout(connectEventStream, 2000);
  };
}

function renderTelemetry(telem) {
  // Update state badges
  const stateBadge = document.getElementById('rig-state-badge');
  stateBadge.textContent = telem.state;
  stateBadge.className = 'badge ' + (
    telem.state === 'RECORDING' ? 'badge-recording' :
    telem.state === 'PROBING' ? 'badge-probing' : 'badge-idle'
  );

  const mockBadge = document.getElementById('mock-mode-badge');
  if (telem.mock_mode) {
    mockBadge.classList.remove('hidden');
  } else {
    mockBadge.classList.add('hidden');
  }

  const camCountBadge = document.getElementById('cam-count-badge');
  camCountBadge.textContent = `${telem.camera_count} CAMERAS`;

  // Update Scale progress badge in header
  if (telem.scale_calibration) {
    updateScaleProgressBadge(telem.scale_calibration);
  }

  // Update Recording Button & Timer
  const recordBtn = document.getElementById('record-btn');
  const recordText = document.getElementById('record-btn-text');
  const timerBox = document.getElementById('live-timer-box');
  const timerDigits = document.getElementById('live-elapsed');

  if (telem.state === 'RECORDING') {
    state.recording = true;
    recordBtn.classList.add('recording');
    recordText.textContent = 'Stop Recording';
    timerBox.classList.remove('hidden');

    const sec = telem.elapsed_sec || 0;
    const mins = Math.floor(sec / 60);
    const remainder = (sec % 60).toFixed(1);
    timerDigits.textContent = `${String(mins).padStart(2, '0')}:${String(remainder).padStart(4, '0')}`;
  } else {
    state.recording = false;
    recordBtn.classList.remove('recording');
    recordText.textContent = 'Record';
    timerBox.classList.add('hidden');
  }

  // Render camera cards if not already created
  if (telem.cameras) {
    updateCameraCards(telem.cameras);
  }
}

// ==========================================================================
// Camera Grid & Cards
// ==========================================================================

function updateCameraCards(cameras) {
  const container = document.getElementById('camera-cards-container');

  for (const [cid, cam] of Object.entries(cameras)) {
    let card = document.getElementById(`cam-card-${cid}`);
    if (!card) {
      card = createCameraCard(cid, cam);
      container.appendChild(card);
      if (state.previewActive) {
        ensurePreviewLoop(cid);
      }
    }

    // Update dynamic stats
    const dot = card.querySelector('.status-dot');
    if (dot) {
      dot.className = `status-dot ${cam.online ? '' : 'offline'}`;
    }

    const frameVal = card.querySelector('.stat-frames');
    if (frameVal && cam.stream) {
      frameVal.textContent = cam.stream.frames || 0;
    }

    const srVal = card.querySelector('.stat-srs');
    if (srVal && cam.stream) {
      srVal.textContent = cam.stream.srs || 0;
    }

    // Update light button active state
    const lightBtn = card.querySelector('.btn-light');
    if (lightBtn && cam.light) {
      const isOn = cam.light.mode === 'Manual' && (cam.light.brightness || 0) > 0;
      lightBtn.classList.toggle('light-on', isOn);
      lightBtn.textContent = isOn ? '💡 On' : '💡 Light';
    }

    // Update flashing overlay if hardware is pulsing
    const flashOverlay = card.querySelector('.flash-overlay');
    if (flashOverlay) {
      if (cam.light && cam.light.is_flashing) {
        card.classList.add('flashing');
        flashOverlay.classList.add('active');
      } else {
        card.classList.remove('flashing');
        flashOverlay.classList.remove('active');
      }
    }
  }
}

function createCameraCard(cid, cam) {
  const card = document.createElement('div');
  card.className = 'camera-card';
  card.id = `cam-card-${cid}`;

  const initialRed = cam.color ? cam.color.gain_red : 50;
  const initialBlue = cam.color ? cam.color.gain_blue : 50;
  const initialShutter = cam.exposure ? cam.exposure.shutter : '1/100';

  card.innerHTML = `
    <div class="card-header">
      <div class="card-title-group">
        <span class="status-dot ${cam.online ? '' : 'offline'}"></span>
        <span class="card-cam-id">${cid.toUpperCase()}</span>
        <span class="card-ip">${cam.ip}</span>
      </div>
      <div class="card-header-actions">
        <button class="btn-card-action btn-flash" onclick="flashCamera('${cid}')" title="Flash LED to identify camera in the rig">
          ⚡ Identify
        </button>
        <button class="btn-card-action btn-light" onclick="toggleCameraLight('${cid}')" title="Toggle white light illuminator">
          💡 Light
        </button>
      </div>
    </div>

    <div class="preview-container">
      <img id="preview-${cid}" class="preview-img" alt="${cid}">
      <div class="preview-overlay-info">${cid.toUpperCase()}</div>
      <div id="preview-badge-${cid}" class="preview-live-badge">LIVE</div>
      <div class="flash-overlay">⚡ IDENTIFYING</div>
    </div>

    <div class="card-stats-footer">
      <div class="card-stats-item">
        <span>Frames:</span>
        <span class="val stat-frames">0</span>
      </div>
      <div class="card-stats-item">
        <span>RTCP SRs:</span>
        <span class="val stat-srs">0</span>
      </div>
      <div class="card-stats-item">
        <span class="badge" style="font-size: 9px; padding: 2px 4px;">SYNC READY</span>
      </div>
    </div>

    <div class="card-accordion">
      <div class="accordion-title" onclick="toggleCardTuning('${cid}')">
        <span>⚙️ Fine-Tune Override</span>
        <span id="acc-arrow-${cid}">▼</span>
      </div>
      <div id="acc-body-${cid}" class="accordion-body hidden" style="display:flex; flex-direction:column; gap:8px; margin-top:6px;">
        <div class="slider-row">
          <span class="slider-tag red-tag">Red Gain</span>
          <input type="range" id="tune-red-${cid}" min="0" max="100" value="${initialRed}" oninput="document.getElementById('val-tune-red-${cid}').textContent = this.value">
          <span class="slider-val" id="val-tune-red-${cid}">${initialRed}</span>
        </div>
        <div class="slider-row">
          <span class="slider-tag blue-tag">Blue Gain</span>
          <input type="range" id="tune-blue-${cid}" min="0" max="100" value="${initialBlue}" oninput="document.getElementById('val-tune-blue-${cid}').textContent = this.value">
          <span class="slider-val" id="val-tune-blue-${cid}">${initialBlue}</span>
        </div>
        <div class="control-row">
          <label>Shutter:</label>
          <select id="tune-shutter-${cid}">
            <option value="1/25" ${initialShutter==='1/25'?'selected':''}>1/25 s</option>
            <option value="1/50" ${initialShutter==='1/50'?'selected':''}>1/50 s</option>
            <option value="1/100" ${initialShutter==='1/100'?'selected':''}>1/100 s</option>
            <option value="1/200" ${initialShutter==='1/200'?'selected':''}>1/200 s</option>
            <option value="1/250" ${initialShutter==='1/250'?'selected':''}>1/250 s</option>
            <option value="1/500" ${initialShutter==='1/500'?'selected':''}>1/500 s</option>
            <option value="1/1000" ${initialShutter==='1/1000'?'selected':''}>1/1000 s</option>
          </select>
          <button class="btn btn-sm btn-primary" onclick="saveSingleCameraTuning('${cid}')">Save</button>
        </div>
      </div>
    </div>
  `;

  return card;
}

async function toggleCardTuning(cid) {
  const body = document.getElementById(`acc-body-${cid}`);
  const arrow = document.getElementById(`acc-arrow-${cid}`);
  if (body.classList.contains('hidden')) {
    body.classList.remove('hidden');
    arrow.textContent = '▲';
    try {
      await refreshCameraTuning(cid);
    } catch (err) {
      showToast(`Could not read ${cid.toUpperCase()} config: ${err.message}`, 'error');
    }
  } else {
    body.classList.add('hidden');
    arrow.textContent = '▼';
  }
}

// ==========================================================================
// Live Preview Snapshots — Concurrency-Limited Self-Scheduling Fetch Loop
// ==========================================================================

function ensurePreviewLoop(cid) {
  if (!state.previewLoops[cid]) {
    state.previewLoops[cid] = {
      timerId: null,
      inFlight: false,
      etag: null,
      objectUrl: null,
      stale: false,
      capturedAt: 0,
      error: null,
    };
  }
  const loop = state.previewLoops[cid];
  if (!loop.inFlight && loop.timerId === null) {
    scheduleCameraPreview(cid, 0);
  }
}

function scheduleCameraPreview(cid, delayMs) {
  const loop = state.previewLoops[cid];
  if (!loop || !state.previewActive) return;
  if (loop.timerId !== null) clearTimeout(loop.timerId);
  loop.timerId = setTimeout(() => {
    loop.timerId = null;
    if (!state.previewActive) return;
    enqueuePreviewFetch(cid);
  }, Math.max(0, delayMs));
}

function enqueuePreviewFetch(cid) {
  const loop = state.previewLoops[cid];
  if (!loop || loop.inFlight || !state.previewActive) return;
  if (!state.previewQueue.includes(cid)) {
    state.previewQueue.push(cid);
  }
  drainPreviewQueue();
}

function drainPreviewQueue() {
  while (state.previewActive && state.previewInFlight < PREVIEW_MAX_IN_FLIGHT && state.previewQueue.length > 0) {
    const cid = state.previewQueue.shift();
    const loop = state.previewLoops[cid];
    if (!loop || loop.inFlight) continue;
    fetchCameraSnapshot(cid);
  }
}

async function fetchCameraSnapshot(cid) {
  const loop = state.previewLoops[cid];
  if (!loop) return;
  loop.inFlight = true;
  state.previewInFlight += 1;
  const startedAt = performance.now();

  try {
    const headers = {};
    if (loop.etag) {
      headers['If-None-Match'] = loop.etag;
    }
    const res = await fetch(`/api/cameras/${cid}/snapshot`, {
      cache: 'no-store',
      headers,
    });

    const stale = res.headers.get('X-Snapshot-Stale') === '1';
    const capturedAt = parseFloat(res.headers.get('X-Captured-At') || '0') || 0;
    const snapErr = res.headers.get('X-Snapshot-Error') || null;
    const newEtag = res.headers.get('ETag');
    loop.stale = stale;
    loop.capturedAt = capturedAt;
    loop.error = snapErr;

    if (res.status === 200) {
      const blob = await res.blob();
      const nextUrl = URL.createObjectURL(blob);
      const prevUrl = loop.objectUrl;
      loop.objectUrl = nextUrl;
      if (newEtag) loop.etag = newEtag;

      const img = document.getElementById(`preview-${cid}`);
      if (img) {
        img.onload = () => {
          if (prevUrl) URL.revokeObjectURL(prevUrl);
        };
        img.src = nextUrl;
      } else if (prevUrl) {
        URL.revokeObjectURL(prevUrl);
      }

      mirrorScalePreview(cid, nextUrl);

      const tsEl = document.getElementById('preview-timestamp');
      if (tsEl) {
        tsEl.textContent = `Updated ${new Date().toLocaleTimeString()}`;
      }
      updatePreviewFreshnessBadge(cid, stale, capturedAt, snapErr);
    } else if (res.status === 304) {
      updatePreviewFreshnessBadge(cid, stale, capturedAt, snapErr);
    } else {
      updatePreviewFreshnessBadge(cid, true, capturedAt, `HTTP ${res.status}`);
    }
  } catch (err) {
    loop.stale = true;
    loop.error = err.message || String(err);
    updatePreviewFreshnessBadge(cid, true, loop.capturedAt, loop.error);
  } finally {
    loop.inFlight = false;
    state.previewInFlight = Math.max(0, state.previewInFlight - 1);
    const elapsed = performance.now() - startedAt;
    if (state.previewActive) {
      scheduleCameraPreview(cid, Math.max(50, PREVIEW_TARGET_INTERVAL_MS - elapsed));
    }
    drainPreviewQueue();
  }
}

function updatePreviewFreshnessBadge(cid, stale, capturedAt, error) {
  const badge = document.getElementById(`preview-badge-${cid}`);
  if (!badge) return;
  if (!stale) {
    badge.textContent = 'LIVE';
    badge.className = 'preview-live-badge';
    badge.title = 'Live 2 FPS preview';
    return;
  }
  const ageSec = capturedAt > 0 ? Math.max(1, Math.round(Date.now() / 1000 - capturedAt)) : null;
  if (capturedAt === 0 && error) {
    badge.textContent = 'OFFLINE';
    badge.className = 'preview-live-badge error';
  } else {
    badge.textContent = ageSec ? `STALE ${ageSec}s` : 'STALE';
    badge.className = 'preview-live-badge stale';
  }
  badge.title = error || 'Preview frame is stale';
}

function refreshPreview(cid) {
  const loop = state.previewLoops[cid];
  if (loop) {
    loop.etag = null;
    if (!loop.inFlight) {
      enqueuePreviewFetch(cid);
    }
  }
}

function togglePreviewPolling(active) {
  state.previewActive = active;
  if (!active) {
    state.previewQueue = [];
    for (const loop of Object.values(state.previewLoops)) {
      if (loop.timerId !== null) {
        clearTimeout(loop.timerId);
        loop.timerId = null;
      }
    }
    document.getElementById('preview-timestamp').textContent = 'Previews paused';
  } else {
    const cards = document.querySelectorAll('.camera-card');
    cards.forEach((card) => {
      const cid = card.id.replace('cam-card-', '');
      ensurePreviewLoop(cid);
    });
  }
}

// ==========================================================================
// Hardware Flash & Identification
// ==========================================================================

async function flashCamera(cid) {
  try {
    const res = await fetch(`/api/cameras/${cid}/flash`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ duration_sec: 3.0, pulses: 3 }),
    });
    const data = await res.json();
    if (res.ok && data.ok) {
      showToast(`⚡ Flashing ${cid.toUpperCase()} (${data.backend || 'ok'})`, 'success');
    } else {
      showToast(`Flash failed on ${cid.toUpperCase()}: ${data.message || data.detail || `HTTP ${res.status}`}`, 'error');
    }
  } catch (err) {
    showToast(`Error flashing ${cid}: ${err}`, 'error');
  }
}

async function flashAllSequence() {
  showToast('⚡ Sequentially flashing all cameras in numerical order...', 'warn');
  const cards = Array.from(document.querySelectorAll('.camera-card'));
  for (let i = 0; i < cards.length; i++) {
    const cid = cards[i].id.replace('cam-card-', '');
    await flashCamera(cid);
    await new Promise((resolve) => setTimeout(resolve, 1000));
  }
}

async function toggleCameraLight(cid) {
  const cam = state.telemetry && state.telemetry.cameras ? state.telemetry.cameras[cid] : null;
  const currentlyOn = Boolean(cam && cam.light && cam.light.mode === 'Manual' && (cam.light.brightness || 0) > 0);
  const nextMode = currentlyOn ? 'Off' : 'Manual';
  const nextBrightness = currentlyOn ? 0 : 100;

  try {
    const res = await fetch(`/api/cameras/${cid}/light?mode=${nextMode}&brightness=${nextBrightness}`, {
      method: 'POST',
    });
    const data = await res.json();
    if (res.ok && data.ok) {
      showToast(`💡 ${cid.toUpperCase()} light ${nextMode === 'Manual' ? 'ON' : 'OFF'} (${data.backend || 'ok'})`, 'success');
    } else {
      showToast(`Light failed on ${cid.toUpperCase()}: ${data.message || data.detail || `HTTP ${res.status}`}`, 'error');
    }
  } catch (err) {
    showToast(`Light toggle error: ${err}`, 'error');
  }
}

async function batchToggleLights(mode, brightness) {
  const cards = Array.from(document.querySelectorAll('.camera-card'));
  const failures = [];
  await Promise.all(cards.map(async (card) => {
    const cid = card.id.replace('cam-card-', '');
    try {
      const res = await fetch(`/api/cameras/${cid}/light?mode=${mode}&brightness=${brightness}`, { method: 'POST' });
      const data = await res.json();
      if (!res.ok || !data.ok) {
        failures.push(`${cid}: ${data.message || data.detail || `HTTP ${res.status}`}`);
      }
    } catch (err) {
      failures.push(`${cid}: ${err.message}`);
    }
  }));
  if (failures.length > 0) {
    showToast(`Lights ${mode} failed on ${failures.length} camera(s): ${failures[0]}`, 'error');
  } else {
    showToast(`Lights set to ${mode} across all ${cards.length} cameras`, 'success');
  }
}

// ==========================================================================
// Guided Scale Calibration (Camera-Pair Distance Measurements)
// ==========================================================================

async function loadScaleCalibration() {
  try {
    const res = await fetch('/api/scale/measurements');
    if (!res.ok) return;
    const data = await res.json();
    state.scale.data = data;
    if (data.summary) {
      updateScaleProgressBadge(data.summary);
    }
    populateScaleCameraSelectors(data.cameras || []);
    if (state.scale.open) {
      renderScaleWorkspace();
    }
  } catch (err) {
    console.error('Failed to load scale calibration', err);
  }
}

function updateScaleProgressBadge(summary) {
  const badge = document.getElementById('scale-progress-badge');
  if (!badge || !summary) return;
  badge.textContent = `${summary.measured_count}/${summary.total_pairs}`;
  if (summary.recommended_met) {
    badge.className = 'badge badge-idle';
    badge.style.background = 'rgba(16, 185, 129, 0.22)';
    badge.style.color = '#34d399';
  } else {
    badge.className = 'badge badge-neutral';
    badge.style.background = '';
    badge.style.color = '';
  }
}

function toggleScalePanel() {
  const panel = document.getElementById('scale-calibration-panel');
  if (!panel) return;
  state.scale.open = !state.scale.open;
  panel.classList.toggle('hidden', !state.scale.open);
  if (state.scale.open) {
    if (!state.scale.data) {
      loadScaleCalibration();
    } else {
      // Jump to first pending pair on open if current is already measured
      const pairs = state.scale.data.pairs || [];
      const firstPending = pairs.findIndex((p) => p.status === 'pending');
      if (firstPending >= 0) {
        state.scale.activeIndex = firstPending;
      }
      renderScaleWorkspace();
    }
  } else {
    clearScaleCardHighlights();
  }
}

function populateScaleCameraSelectors(cameras) {
  const selA = document.getElementById('scale-add-cam-a');
  const selB = document.getElementById('scale-add-cam-b');
  if (!selA || !selB || !cameras.length) return;
  const opts = cameras.map((c) => `<option value="${c}">${c.toUpperCase()}</option>`).join('');
  selA.innerHTML = opts;
  selB.innerHTML = opts;
  if (cameras.length > 1) {
    selB.selectedIndex = 1;
  }
}

function getActiveScalePair() {
  const pairs = state.scale.data?.pairs || [];
  if (!pairs.length) return null;
  if (state.scale.activeIndex >= pairs.length) {
    state.scale.activeIndex = pairs.length - 1;
  }
  if (state.scale.activeIndex < 0) {
    state.scale.activeIndex = 0;
  }
  return pairs[state.scale.activeIndex];
}

function mirrorScalePreview(cid, objectUrl) {
  if (!state.scale.open) return;
  const pair = getActiveScalePair();
  if (!pair) return;
  if (pair.cam_a === cid) {
    const imgA = document.getElementById('scale-preview-a');
    if (imgA) imgA.src = objectUrl;
  }
  if (pair.cam_b === cid) {
    const imgB = document.getElementById('scale-preview-b');
    if (imgB) imgB.src = objectUrl;
  }
}

function clearScaleCardHighlights() {
  document.querySelectorAll('.camera-card.scale-target-a, .camera-card.scale-target-b').forEach((el) => {
    el.classList.remove('scale-target-a', 'scale-target-b');
  });
}

function renderScaleWorkspace() {
  const data = state.scale.data;
  if (!data) return;

  const refSel = document.getElementById('scale-ref-point');
  if (refSel && data.reference_point) {
    refSel.value = data.reference_point;
  }

  const summary = data.summary || { measured_count: 0, total_pairs: 0 };
  updateScaleProgressBadge(summary);
  const summaryEl = document.getElementById('scale-summary-text');
  if (summaryEl) {
    summaryEl.textContent = `${summary.measured_count} / ${summary.total_pairs} measured (${summary.cameras_covered_count || 0}/${summary.total_cameras || 0} cams covered)`;
  }

  const pairs = data.pairs || [];
  const active = getActiveScalePair();

  clearScaleCardHighlights();

  if (active) {
    const idx = state.scale.activeIndex;
    document.getElementById('scale-step-badge').textContent = `PAIR ${idx + 1} OF ${pairs.length}`;
    const stPill = document.getElementById('scale-active-status');
    stPill.textContent = active.status.toUpperCase();
    stPill.className = `scale-status-pill status-${active.status}`;

    document.getElementById('scale-instruction-title').innerHTML =
      `Measure distance: <span class="cam-tag-a">${active.cam_a.toUpperCase()}</span> ↔ <span class="cam-tag-b">${active.cam_b.toUpperCase()}</span>`;

    const refDesc = REFERENCE_POINT_LABELS[data.reference_point] || data.reference_point;
    document.getElementById('scale-instruction-sub').textContent =
      `Measure ${refDesc}. Baseline: ${active.reason}.`;

    document.getElementById('scale-label-a').textContent = `A: ${active.cam_a.toUpperCase()}`;
    document.getElementById('scale-label-b').textContent = `B: ${active.cam_b.toUpperCase()}`;
    document.getElementById('btn-scale-flash-a').textContent = `⚡ Flash ${active.cam_a.toUpperCase()}`;
    document.getElementById('btn-scale-flash-b').textContent = `⚡ Flash ${active.cam_b.toUpperCase()}`;

    const distInput = document.getElementById('scale-distance-input');
    const unitSel = document.getElementById('scale-unit-select');
    const noteInput = document.getElementById('scale-note-input');
    distInput.value = active.raw_value !== null && active.raw_value !== undefined ? active.raw_value : '';
    unitSel.value = active.unit || data.default_unit || 'mm';
    noteInput.value = active.notes || '';

    // Reuse cached preview blob URLs immediately
    const loopA = state.previewLoops[active.cam_a];
    const loopB = state.previewLoops[active.cam_b];
    const imgA = document.getElementById('scale-preview-a');
    const imgB = document.getElementById('scale-preview-b');
    if (imgA && loopA && loopA.objectUrl) imgA.src = loopA.objectUrl;
    if (imgB && loopB && loopB.objectUrl) imgB.src = loopB.objectUrl;

    // Highlight active cameras in grid
    if (state.scale.open) {
      const cardA = document.getElementById(`cam-card-${active.cam_a}`);
      const cardB = document.getElementById(`cam-card-${active.cam_b}`);
      if (cardA) cardA.classList.add('scale-target-a');
      if (cardB) cardB.classList.add('scale-target-b');
    }
  } else {
    document.getElementById('scale-instruction-title').textContent = 'No camera pairs configured';
    document.getElementById('scale-instruction-sub').textContent = 'Add a custom pair or regenerate recommended pairs.';
  }

  // Render checklist table
  const tbody = document.getElementById('scale-pairs-tbody');
  if (tbody) {
    tbody.innerHTML = pairs.map((p, i) => {
      const isActive = i === state.scale.activeIndex;
      const distStr = p.distance_m !== null && p.distance_m !== undefined
        ? `${p.raw_value} ${p.unit} (${p.distance_m.toFixed(3)} m)`
        : '—';
      return `
        <tr class="${isActive ? 'active-row' : ''}" onclick="selectScalePair(${i})">
          <td><strong>${p.cam_a.toUpperCase()} ↔ ${p.cam_b.toUpperCase()}</strong></td>
          <td class="text-muted">${p.reason || ''}</td>
          <td>${distStr}</td>
          <td><span class="scale-status-pill status-${p.status}">${p.status}</span></td>
          <td>
            <button class="btn-card-action" onclick="event.stopPropagation(); deleteScalePair('${p.pair_id}')" title="Remove pair">✕</button>
          </td>
        </tr>
      `;
    }).join('');
  }
}

function selectScalePair(index) {
  state.scale.activeIndex = index;
  renderScaleWorkspace();
}

function stepScalePair(delta) {
  const pairs = state.scale.data?.pairs || [];
  if (!pairs.length) return;
  state.scale.activeIndex = (state.scale.activeIndex + delta + pairs.length) % pairs.length;
  renderScaleWorkspace();
}

async function saveScaleMeasurement(advance = true) {
  const pair = getActiveScalePair();
  if (!pair) return;
  const valRaw = document.getElementById('scale-distance-input').value;
  const value = parseFloat(valRaw);
  const unit = document.getElementById('scale-unit-select').value;
  const notes = document.getElementById('scale-note-input').value.trim();
  const refPoint = document.getElementById('scale-ref-point').value;

  if (!Number.isFinite(value) || value <= 0) {
    showToast('Enter a positive distance value.', 'error');
    return;
  }

  try {
    const res = await fetch(`/api/scale/pairs/${encodeURIComponent(pair.pair_id)}`, {
      method: 'PUT',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        value,
        unit,
        status: 'measured',
        notes,
        reference_point: refPoint,
      }),
    });
    const data = await res.json();
    if (!res.ok) {
      showToast(`Failed to save measurement: ${data.detail || `HTTP ${res.status}`}`, 'error');
      return;
    }
    state.scale.data = data;
    showToast(`Saved ${pair.cam_a.toUpperCase()} ↔ ${pair.cam_b.toUpperCase()}: ${value} ${unit}`, 'success');

    if (advance) {
      const pairs = data.pairs || [];
      const nextPending = pairs.findIndex((p, i) => i > state.scale.activeIndex && p.status === 'pending');
      if (nextPending >= 0) {
        state.scale.activeIndex = nextPending;
      } else if (state.scale.activeIndex + 1 < pairs.length) {
        state.scale.activeIndex += 1;
      }
    }
    renderScaleWorkspace();
    document.getElementById('scale-distance-input').focus();
  } catch (err) {
    showToast(`Error saving measurement: ${err}`, 'error');
  }
}

async function skipScalePair() {
  const pair = getActiveScalePair();
  if (!pair) return;
  try {
    const res = await fetch(`/api/scale/pairs/${encodeURIComponent(pair.pair_id)}`, {
      method: 'PUT',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ status: 'skipped' }),
    });
    const data = await res.json();
    if (res.ok) {
      state.scale.data = data;
      stepScalePair(1);
    }
  } catch (err) {
    showToast(`Error skipping pair: ${err}`, 'error');
  }
}

async function addCustomScalePair() {
  const camA = document.getElementById('scale-add-cam-a').value;
  const camB = document.getElementById('scale-add-cam-b').value;
  if (!camA || !camB || camA === camB) {
    showToast('Select two different cameras.', 'error');
    return;
  }
  try {
    const res = await fetch('/api/scale/pairs', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ cam_a: camA, cam_b: camB, reason: 'Custom pair' }),
    });
    const data = await res.json();
    if (!res.ok) {
      showToast(`Could not add pair: ${data.detail || `HTTP ${res.status}`}`, 'error');
      return;
    }
    state.scale.data = data;
    state.scale.activeIndex = Math.max(0, (data.pairs || []).length - 1);
    renderScaleWorkspace();
  } catch (err) {
    showToast(`Error adding pair: ${err}`, 'error');
  }
}

async function deleteScalePair(pairId) {
  try {
    const res = await fetch(`/api/scale/pairs/${encodeURIComponent(pairId)}`, { method: 'DELETE' });
    const data = await res.json();
    if (res.ok) {
      state.scale.data = data;
      renderScaleWorkspace();
    }
  } catch (err) {
    showToast(`Error deleting pair: ${err}`, 'error');
  }
}

async function regenerateScalePairs() {
  try {
    const res = await fetch('/api/scale/pairs/generate', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ preserve_measured: true }),
    });
    const data = await res.json();
    if (res.ok) {
      state.scale.data = data;
      state.scale.activeIndex = 0;
      renderScaleWorkspace();
      showToast(`Regenerated ${data.pairs.length} recommended pairs (kept measured values).`, 'success');
    }
  } catch (err) {
    showToast(`Error regenerating pairs: ${err}`, 'error');
  }
}

async function updateScaleReferencePoint(refPoint) {
  try {
    const res = await fetch('/api/scale/settings', {
      method: 'PUT',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ reference_point: refPoint }),
    });
    if (res.ok) {
      state.scale.data = await res.json();
      renderScaleWorkspace();
    }
  } catch (err) {
    showToast(`Failed to update reference point: ${err}`, 'error');
  }
}

async function flashActiveScalePair(mode) {
  const pair = getActiveScalePair();
  if (!pair) return;
  try {
    const res = await fetch('/api/cameras/flash-pair', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        cam_a: pair.cam_a,
        cam_b: pair.cam_b,
        mode,
        duration_sec: 4.0,
        pulses: 4,
      }),
    });
    const data = await res.json();
    if (res.ok && data.ok) {
      const label = mode === 'alternating' ? 'Alternating' : 'Flashing';
      showToast(`⚡ ${label} ${pair.cam_a.toUpperCase()} ↔ ${pair.cam_b.toUpperCase()}`, 'success');
    } else {
      showToast(`Pair flash failed: ${data.message || data.detail || `HTTP ${res.status}`}`, 'error');
    }
  } catch (err) {
    showToast(`Error flashing pair: ${err}`, 'error');
  }
}

async function flashActiveScaleSingle(which) {
  const pair = getActiveScalePair();
  if (!pair) return;
  await flashCamera(which === 'a' ? pair.cam_a : pair.cam_b);
}

// ==========================================================================
// Universal Master Calibration ("Apply to All")
// ==========================================================================

function updateMasterSliders() {
  const gainsEnabled = document.getElementById('master-wb-mode').value !== 'Auto';
  document.getElementById('master-wb-red').disabled = !gainsEnabled;
  document.getElementById('master-wb-blue').disabled = !gainsEnabled;
}

async function refreshCameraTuning(cid) {
  const res = await fetch(`/api/cameras/${cid}/config`);
  const data = await res.json();
  if (!res.ok || !data.ok) {
    throw new Error(data.error || data.detail || `HTTP ${res.status}`);
  }

  const red = document.getElementById(`tune-red-${cid}`);
  const blue = document.getElementById(`tune-blue-${cid}`);
  const shutter = document.getElementById(`tune-shutter-${cid}`);
  if (!red || !blue || !shutter) return data;

  red.value = data.color.gain_red;
  blue.value = data.color.gain_blue;
  document.getElementById(`val-tune-red-${cid}`).textContent = data.color.gain_red;
  document.getElementById(`val-tune-blue-${cid}`).textContent = data.color.gain_blue;
  if (![...shutter.options].some((option) => option.value === data.exposure.shutter)) {
    shutter.add(new Option(`${data.exposure.shutter} s`, data.exposure.shutter));
  }
  shutter.value = data.exposure.shutter;
  return data;
}

function collectConfigFailures(results, prefix = '') {
  const failures = [];
  for (const [key, value] of Object.entries(results || {})) {
    if (value && typeof value === 'object' && 'ok' in value) {
      if (!value.ok) failures.push(`${prefix}${key}: ${value.message}`);
    } else if (value && typeof value === 'object') {
      failures.push(...collectConfigFailures(value, `${prefix}${key} `));
    }
  }
  return failures;
}

function applyPreset(presetKey) {
  const p = PRESETS[presetKey];
  if (!p) return;

  document.getElementById('master-wb-mode').value = p.wb_mode;
  document.getElementById('master-wb-red').value = p.red;
  document.getElementById('val-wb-red').textContent = p.red;
  document.getElementById('master-wb-blue').value = p.blue;
  document.getElementById('val-wb-blue').textContent = p.blue;

  document.getElementById('master-exp-mode').value = p.exp_mode;
  document.getElementById('master-shutter').value = p.shutter;
  document.getElementById('master-gain-max').value = p.gain;
  document.getElementById('val-exp-gain').textContent = p.gain;

  document.getElementById('master-brightness').value = p.brightness;
  document.getElementById('val-brightness').textContent = p.brightness;
  document.getElementById('master-contrast').value = p.contrast;
  document.getElementById('val-contrast').textContent = p.contrast;
  updateMasterSliders();
}

async function applyMasterSettingsToAll() {
  const payload = {
    white_balance: {
      style: document.getElementById('master-wb-mode').value,
      gain_red: parseInt(document.getElementById('master-wb-red').value, 10),
      gain_blue: parseInt(document.getElementById('master-wb-blue').value, 10),
      gain_green: 50,
    },
    exposure: {
      mode: document.getElementById('master-exp-mode').value,
      shutter: document.getElementById('master-shutter').value,
      gain_max: parseInt(document.getElementById('master-gain-max').value, 10),
    },
    picture: {
      brightness: parseInt(document.getElementById('master-brightness').value, 10),
      contrast: parseInt(document.getElementById('master-contrast').value, 10),
    },
  };

  try {
    const res = await fetch('/api/cameras/batch-config', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(payload),
    });
    const data = await res.json();
    const cids = data.updated_cameras || [];
    const refreshResults = await Promise.allSettled(cids.map((cid) => refreshCameraTuning(cid)));
    const failures = collectConfigFailures(data.results);
    refreshResults.forEach((result, index) => {
      if (result.status === 'rejected') failures.push(`${cids[index]} readback: ${result.reason.message}`);
      refreshPreview(cids[index]);
    });
    if (!res.ok || !data.ok || failures.length > 0) {
      showToast(`Batch sync failed: ${failures[0] || data.detail || 'camera rejected settings'}`, 'error');
    } else {
      showToast(`Verified settings on all ${cids.length} cameras`, 'success');
    }
  } catch (err) {
    showToast(`Network error syncing settings: ${err}`, 'error');
  }
}

async function saveSingleCameraTuning(cid) {
  const red = parseInt(document.getElementById(`tune-red-${cid}`).value, 10);
  const blue = parseInt(document.getElementById(`tune-blue-${cid}`).value, 10);
  const shutter = document.getElementById(`tune-shutter-${cid}`).value;

  try {
    const res = await fetch(`/api/cameras/${cid}/config`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        wb: { style: 'Manual', gain_red: red, gain_blue: blue, gain_green: 50 },
        exp: { mode: 'Manual', shutter: shutter, gain_max: 50 },
      }),
    });
    const data = await res.json();
    const failures = collectConfigFailures(data.results);
    try {
      await refreshCameraTuning(cid);
    } catch (err) {
      failures.push(`readback: ${err.message}`);
    }
    refreshPreview(cid);
    if (!res.ok || !data.ok || failures.length > 0) {
      showToast(`Failed to save ${cid.toUpperCase()}: ${failures[0] || data.detail || 'camera rejected settings'}`, 'error');
    } else {
      showToast(`Saved and verified tuning for ${cid.toUpperCase()}`, 'success');
    }
  } catch (err) {
    showToast(`Error saving ${cid}: ${err}`, 'error');
  }
}

// ==========================================================================
// Recording Lifecycle
// ==========================================================================

async function toggleRecording() {
  if (state.recording) {
    try {
      const res = await fetch('/api/record/stop', { method: 'POST' });
      const data = await res.json();
      showToast(`Recording stopped. Manifest saved: ${data.manifest}`, 'success');
    } catch (err) {
      showToast(`Error stopping recording: ${err}`, 'error');
    }
  } else {
    const sessionName = document.getElementById('session-name').value.trim();
    const durationInput = document.getElementById('duration-sec').value;
    const durationSec = durationInput ? parseFloat(durationInput) : null;
    const autoExtract = document.getElementById('auto-extract').checked;

    try {
      const res = await fetch('/api/record/start', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          session_name: sessionName || null,
          duration_sec: durationSec,
          auto_extract: autoExtract,
        }),
      });
      const data = await res.json();
      if (res.ok) {
        showToast(`🔴 Recording started: ${data.session.run_id}`, 'warn');
      } else {
        showToast(`Failed to start recording: ${data.detail}`, 'error');
      }
    } catch (err) {
      showToast(`Error starting recording: ${err}`, 'error');
    }
  }
}

// ==========================================================================
// Diagnostics & Probe Modal
// ==========================================================================

async function triggerProbeAll() {
  const modal = document.getElementById('probe-modal');
  const tableContainer = document.getElementById('probe-results-table');
  modal.classList.remove('hidden');
  tableContainer.innerHTML = '<p class="text-muted">🔍 Probing camera streams and RTCP Sender Reports... please wait 4 seconds.</p>';

  try {
    const res = await fetch('/api/probe', { method: 'POST' });
    const data = await res.json();
    renderProbeTable(data.probe_results);
  } catch (err) {
    tableContainer.innerHTML = `<p class="diag-fail">Probe failed: ${err}</p>`;
  }
}

function renderProbeTable(results) {
  const tableContainer = document.getElementById('probe-results-table');
  if (!results || results.length === 0) {
    tableContainer.innerHTML = '<p class="text-muted">No probe results available.</p>';
    return;
  }

  let html = `
    <table class="diag-table">
      <thead>
        <tr>
          <th>Camera</th>
          <th>Status</th>
          <th>Codec</th>
          <th>Resolution</th>
          <th>Frames</th>
          <th>RTCP SRs (≥2)</th>
          <th>Sync Status</th>
        </tr>
      </thead>
      <tbody>
  `;

  for (const r of results) {
    const srsPass = (r.srs || 0) >= 2;
    html += `
      <tr>
        <td><strong>${r.camera_id.toUpperCase()}</strong></td>
        <td><span class="${r.ok ? 'diag-pass' : 'diag-fail'}">${r.ok ? 'ONLINE' : 'FAILED'}</span></td>
        <td>${r.codec || '—'}</td>
        <td>${r.resolution || '—'}</td>
        <td>${r.frames || 0}</td>
        <td>${r.srs || 0}</td>
        <td><span class="${srsPass ? 'diag-pass' : 'diag-fail'}">${srsPass ? 'READY' : 'LOW CONFIDENCE'}</span></td>
      </tr>
    `;
  }

  html += '</tbody></table>';
  tableContainer.innerHTML = html;
}

function closeProbeModal() {
  document.getElementById('probe-modal').classList.add('hidden');
}

// ==========================================================================
// Toast Notifications
// ==========================================================================

function showToast(message, type = 'info') {
  const container = document.getElementById('toast-container');
  const toast = document.createElement('div');
  toast.className = `toast toast-${type}`;
  toast.textContent = message;
  container.appendChild(toast);

  setTimeout(() => {
    toast.style.opacity = '0';
    toast.style.transform = 'translateX(20px)';
    setTimeout(() => toast.remove(), 300);
  }, 4000);
}
