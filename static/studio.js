import { initializeAges, setAge, ageDifference, buildReport } from './face-age.js';

// State
let currentFileBlob = null;
let currentAnalysisData = null;
let selectedFaceIndex = 0;
let loadedOriginalImg = null;
let webcamStream = null;

// DOM Elements
const fileInput = document.getElementById('file-input');
const cameraInput = document.getElementById('camera-input');
const mobile = document.body.classList.contains('mobile');
const serverStatus = document.getElementById('server-status');
const dropzone = document.getElementById('dropzone');
const btnSample = document.getElementById('btn-sample');
const chronoAgeInput = document.getElementById('chrono-age-input');
const detectorSelect = document.getElementById('detector-select');
const alreadyCroppedInput = document.getElementById('already-cropped-input');
const btnAnalyze = document.getElementById('btn-analyze');
const loadingBanner = document.getElementById('loading-banner');
const loadingBannerText = document.getElementById('loading-banner-text');
const errorBanner = document.getElementById('error-banner');
const errorBannerText = document.getElementById('error-banner-text');

const photoCanvas = document.getElementById('photo-canvas');
const canvasPlaceholder = document.getElementById('canvas-placeholder');
const showLandmarksToggle = document.getElementById('show-landmarks-toggle');
const faceSelectorContainer = document.getElementById('face-selector-container');
const faceSelectorStrip = document.getElementById('face-selector-strip');
const faceCountBadge = document.getElementById('face-count-badge');

// Webcam DOM
const btnWebcamToggle = document.getElementById('btn-webcam-toggle');
const webcamBtnLabel = document.getElementById('webcam-btn-label');
const webcamPanel = document.getElementById('webcam-panel');
const webcamVideo = document.getElementById('webcam-video');
const btnWebcamCapture = document.getElementById('btn-webcam-capture');

// Results DOM
const valPredictedAge = document.getElementById('val-predicted-age');
const valAgeGap = document.getElementById('val-age-gap');
const valAgeGapStatus = document.getElementById('val-age-gap-status');
const valFaceConf = document.getElementById('val-face-conf');
const inferenceTimeBadge = document.getElementById('inference-time-badge');
const btnExportJson = document.getElementById('btn-export-json');
const ageGapGaugeWrapper = document.getElementById('age-gap-gauge-wrapper');
const ageGapMarker = document.getElementById('age-gap-marker');

// Attention DOM
const imgAlignedFace = document.getElementById('img-aligned-face');
const imgAttnHeatmap = document.getElementById('img-attn-heatmap');
const heatmapOpacitySlider = document.getElementById('heatmap-opacity-slider');
const heatmapOpacityLabel = document.getElementById('heatmap-opacity-label');
const togglePatchGrid = document.getElementById('toggle-patch-grid');
const patchGridLayer = document.getElementById('patch-grid-layer');
const regionalBarsContainer = document.getElementById('regional-bars-container');

// MAE DOM
const btnRunMae = document.getElementById('btn-run-mae');
const maeBtnText = document.getElementById('mae-btn-text');
const btnRerollMae = document.getElementById('btn-reroll-mae');
const maeMaskSlider = document.getElementById('mae-mask-slider');
const maeMaskRatioLabel = document.getElementById('mae-mask-ratio-label');
const maeLossVal = document.getElementById('mae-loss-val');
const maeTimeVal = document.getElementById('mae-time-val');
const maeVisibleSub = document.getElementById('mae-visible-sub');

function showError(msg) {
  errorBannerText.textContent = msg;
  errorBanner.classList.remove('hidden');
}

function hideError() {
  errorBanner.classList.add('hidden');
}

// Update top status pills
async function refreshStatus() {
  try {
    const res = await fetch('/api/status');
    const st = await res.json();
    updateStatusPills(st);
  } catch (e) {
    byId('status-device').textContent = 'Server unavailable';
    if (serverStatus) serverStatus.textContent = 'Server unavailable';
  }
}

function updateStatusPills(st) {
  if (!st) return;
  if (serverStatus) serverStatus.textContent = 'Web · ' + st.device.toUpperCase() + ' server';
  byId('status-device').textContent = 'Device · ' + st.device.toUpperCase();
  for (const key of ['age','mae']) {
    const state = st[key + '_model_loaded'] ? 'Ready' :
      st[key + '_checkpoint_cached'] ? 'Cached on disk' : 'Downloads on first use';
    byId('status-' + key + '-model').textContent = (key === 'age' ? 'FaceAge' : 'MAE') + ' · ' + state;
  }
}

const byId = id => document.getElementById(id);
const modes = {
  scan: ['Portrait', 'Estimate facial age, inspect the model’s attention and explore a face in 3D.'],
  heat: ['Attention map', 'Choose a portrait to see which regions received the most attention.'],
  mae: ['Patch reconstruction', 'Choose a portrait to experiment with masking and reconstruction.'],
  mesh: ['3D Studio', 'Choose a portrait to map landmarks or build a rotatable head.']
};
let analysisId = 0, reconstructionId = 0, sourceId = 0;
let isSample = false;
function showMode(mode) {
  if (mode !== 'mesh') window.gnmStopLive?.();
  dropzone.dataset.mode = mode;
  for (const button of document.querySelectorAll('nav button')) {
    button.setAttribute('aria-pressed', button.dataset.mode === mode);
  }
  for (const panel of document.querySelectorAll('[data-panel]')) {
    panel.hidden = !currentAnalysisData || panel.dataset.panel !== mode;
  }
  btnSample.hidden = !mobile && !currentAnalysisData;
  byId('welcome').hidden = !!currentAnalysisData;
  byId('intro').textContent = modes[mode][1];
  const suffix = mobile ? '' : ' · Face ' + (selectedFaceIndex + 1);
  byId('view-title').textContent = currentAnalysisData || mobile
    ? modes[mode][0] + suffix : 'Sample portrait';
  if (mobile) {
    document.querySelector('.portrait').hidden = !!currentAnalysisData && mode !== 'scan';
    window.scrollTo(0, 0);
    dropzone.scrollTop = 0;
  }
}
document.querySelectorAll('nav button').forEach(button => {
  button.onclick = () => showMode(button.dataset.mode);
});
byId('settings').onclick = () => byId('preferences').showModal();
byId('dismiss').onclick = hideError;
byId('upload').onclick = () => fileInput.click();
byId('pick')?.addEventListener('click', () => fileInput.click());
byId('cancel-camera')?.addEventListener('click', stopWebcam);
// Embedded browsers may ignore or deny native fullscreen. Expand within the page too.
function expandViewer(expanded) {
  dropzone.classList.toggle('expanded', expanded);
  const label = expanded ? 'Exit fullscreen' : 'Toggle fullscreen';
  byId('fullscreen').setAttribute('aria-label', label);
  byId('fullscreen').title = label;
}
byId('fullscreen').onclick = async () => {
  if (dropzone.classList.contains('expanded')) {
    expandViewer(false);
    if (document.fullscreenElement) await document.exitFullscreen();
    return;
  }
  expandViewer(true);
  if (document.fullscreenEnabled) {
    try { await dropzone.requestFullscreen(); }
    catch { /* Keep the expanded layout. */ }
  }
};
document.addEventListener('fullscreenchange', () => expandViewer(document.fullscreenElement === dropzone));
document.addEventListener('keydown', event => {
  if (event.key === 'Escape' && !document.fullscreenElement) expandViewer(false);
});
const params = new URLSearchParams(location.search);
const tab = params.get('tab');
const initialMode = tab === 'heatmap' ? 'heat' : tab;
showMode(mobile && Object.hasOwn(modes, initialMode) ? initialMode : 'scan');
canvasPlaceholder.onclick = () => btnSample.click();
btnSample.addEventListener('click', async () => {
  const request = ++sourceId;
  try {
    const res = await fetch('/static/sample_face.jpg');
    if (!res.ok) throw new Error('Sample portrait file not found.');
    const blob = await res.blob();
    if (request !== sourceId) return;
    alreadyCroppedInput.checked = false;
    handleSelectedBlob(new File([blob], 'sample_face.jpg', {type:'image/jpeg'}), true);
  } catch (err) {
    if (request === sourceId) showError('Could not load sample portrait: ' + err.message);
  }
});

// File selection & Drag-and-Drop
for (const input of [fileInput, cameraInput]) {
  input?.addEventListener('change', () => {
    const file = input.files?.[0];
    input.value = '';
    if (file) handleSelectedBlob(file);
  });
}

dropzone.addEventListener('dragover', (e) => {
  e.preventDefault();
  dropzone.classList.add('dragging');
});
dropzone.addEventListener('dragleave', () => {
  dropzone.classList.remove('dragging');
});
dropzone.addEventListener('drop', (e) => {
  e.preventDefault();
  dropzone.classList.remove('dragging');
  if (e.dataTransfer.files && e.dataTransfer.files[0]) {
    handleSelectedBlob(e.dataTransfer.files[0]);
  }
});

function handleSelectedBlob(blob, sample = false) {
  ++sourceId;
  stopWebcam();
  currentFileBlob = blob;
  isSample = sample;
  runAnalysis();
}

// Webcam Controls
btnWebcamToggle.addEventListener('click', async () => {
  window.gnmStopLive?.();
  if (cameraInput) return cameraInput.click();
  if (webcamStream) {
    stopWebcam();
    return;
  }
  btnWebcamToggle.disabled = true;
  try {
    webcamStream = await navigator.mediaDevices.getUserMedia({ video: { facingMode: 'user', width: 1280, height: 720 } });
    webcamVideo.srcObject = webcamStream;
    webcamPanel.classList.remove('hidden');
    webcamBtnLabel.textContent = 'Close Webcam';
  } catch (err) {
    showError('Could not access webcam: ' + err.message);
  } finally {
    btnWebcamToggle.disabled = false;
  }
});

function stopWebcam() {
  if (webcamStream) {
    webcamStream.getTracks().forEach(t => t.stop());
    webcamStream = null;
  }
  if (webcamVideo) webcamVideo.srcObject = null;
  webcamPanel?.classList.add('hidden');
  webcamBtnLabel.textContent = 'Camera';
}

window.addEventListener('gnm-before-live', stopWebcam);
window.addEventListener('pagehide', stopWebcam);
btnWebcamCapture?.addEventListener('click', () => {
  if (!webcamStream) return;
  const tempCanvas = document.createElement('canvas');
  tempCanvas.width = webcamVideo.videoWidth || 640;
  tempCanvas.height = webcamVideo.videoHeight || 480;
  const ctx = tempCanvas.getContext('2d');
  ctx.drawImage(webcamVideo, 0, 0, tempCanvas.width, tempCanvas.height);
  tempCanvas.toBlob((blob) => {
    if (blob) {
      stopWebcam();
      handleSelectedBlob(new File([blob], 'webcam_capture.jpg', { type: 'image/jpeg' }));
    }
  }, 'image/jpeg', 0.95);
});

// Analyze API Call
btnAnalyze.addEventListener('click', () => {
  if (currentFileBlob) runAnalysis();
});

async function runAnalysis() {
  if (!currentFileBlob) return;
  const request = ++analysisId;
  ++reconstructionId;
  window.gnmSelect?.(null);
  currentAnalysisData = loadedOriginalImg = null;
  faceSelectorContainer.classList.add('hidden');
  canvasPlaceholder.classList.remove('hidden');
  showMode(dropzone.dataset.mode);
  hideError();
  btnAnalyze.disabled = btnExportJson.disabled = true;
  loadingBanner.classList.remove('hidden');
  loadingBannerText.textContent = 'Detecting faces and estimating age…';
  const formData = new FormData();
  formData.append('file', currentFileBlob);
  formData.append('already_cropped', alreadyCroppedInput.checked);
  formData.append('detector_backend', detectorSelect.value);
  try {
    const res = await fetch('/api/analyze', {method:'POST', body:formData});
    const data = await res.json();
    if (!res.ok) throw new Error(data.detail || 'Analysis request failed');
    if (!data.faces?.length) throw new Error('No face found. Try a clearer portrait.');
    const img = new Image();
    img.src = data.original_image_b64;
    await img.decode();
    if (request !== analysisId) return;
    currentAnalysisData = data;
    loadedOriginalImg = img;
    initializeAges(data.faces, isSample);
    btnExportJson.disabled = false;
    updateStatusPills(data.status);
    selectFace(0);
  } catch (err) {
    if (request === analysisId) showError('Analysis error: ' + err.message);
  } finally {
    if (request === analysisId) {
      btnAnalyze.disabled = false;
      loadingBanner.classList.add('hidden');
    }
  }
}

// Export JSON report
btnExportJson.addEventListener('click', () => {
  if (!currentAnalysisData) return;
  const exportPayload = buildReport(currentAnalysisData);
  const blob = new Blob([JSON.stringify(exportPayload, null, 2)], { type: 'application/json' });
  const url = URL.createObjectURL(blob);
  const a = document.createElement('a');
  a.href = url;
  a.download = 'fahr_face_analysis_report.json';
  a.click();
  URL.revokeObjectURL(url);
});

// Draw original image + bounding boxes + 5-point landmarks on canvas
function renderPhotoCanvas() {
  if (!loadedOriginalImg || !currentAnalysisData) return;
  canvasPlaceholder.classList.add('hidden');
  photoCanvas.classList.remove('hidden');

  photoCanvas.width = loadedOriginalImg.width;
  photoCanvas.height = loadedOriginalImg.height;
  const ctx = photoCanvas.getContext('2d');
  ctx.drawImage(loadedOriginalImg, 0, 0);

  const faces = currentAnalysisData.faces || [];
  const scaleFactor = Math.max(1, Math.min(loadedOriginalImg.width, loadedOriginalImg.height) / 400);

  faces.forEach((f, idx) => {
    const isSelected = idx === selectedFaceIndex;
    const [x, y, w, h] = f.bbox;

    ctx.strokeStyle = isSelected ? '#38bdf8' : 'rgba(148, 163, 184, 0.75)';
    ctx.lineWidth = (isSelected ? 3.5 : 2) * scaleFactor;
    ctx.strokeRect(x, y, w, h);

    // Label pill above box
    const label = `Face #${idx + 1}: ${f.predicted_age.toFixed(1)} yrs`;
    ctx.font = `bold ${Math.round(13 * scaleFactor)}px Inter, sans-serif`;
    const textWidth = ctx.measureText(label).width;
    const pad = 6 * scaleFactor;
    const pillH = 22 * scaleFactor;
    const pillY = Math.max(0, y - pillH - 2);

    ctx.fillStyle = isSelected ? '#0284c7' : 'rgba(15, 23, 42, 0.85)';
    ctx.fillRect(x, pillY, textWidth + pad * 2, pillH);
    ctx.fillStyle = '#ffffff';
    ctx.fillText(label, x + pad, pillY + pillH * 0.72);

    // Draw 5 landmarks if toggled
    if (showLandmarksToggle.checked && f.landmarks) {
      const pts = [
        { pt: f.landmarks.right_eye, color: '#38bdf8' },
        { pt: f.landmarks.left_eye, color: '#38bdf8' },
        { pt: f.landmarks.nose, color: '#facc15' },
        { pt: f.landmarks.right_mouth, color: '#f472b6' },
        { pt: f.landmarks.left_mouth, color: '#f472b6' },
      ];
      // Draw eye alignment line
      ctx.beginPath();
      ctx.moveTo(f.landmarks.right_eye[0], f.landmarks.right_eye[1]);
      ctx.lineTo(f.landmarks.left_eye[0], f.landmarks.left_eye[1]);
      ctx.strokeStyle = 'rgba(56, 189, 248, 0.8)';
      ctx.lineWidth = 2 * scaleFactor;
      ctx.stroke();

      pts.forEach(({ pt, color }) => {
        ctx.beginPath();
        ctx.arc(pt[0], pt[1], 4 * scaleFactor, 0, Math.PI * 2);
        ctx.fillStyle = color;
        ctx.fill();
      });
    }
  });
}

showLandmarksToggle.addEventListener('change', renderPhotoCanvas);

// Click on canvas to switch selected face
photoCanvas.addEventListener('click', (e) => {
  if (!currentAnalysisData || !loadedOriginalImg) return;
  const rect = photoCanvas.getBoundingClientRect();
  const clickX = ((e.clientX - rect.left) / rect.width) * photoCanvas.width;
  const clickY = ((e.clientY - rect.top) / rect.height) * photoCanvas.height;

  const faces = currentAnalysisData.faces || [];
  for (let i = 0; i < faces.length; i++) {
    const [x, y, w, h] = faces[i].bbox;
    if (clickX >= x && clickX <= x + w && clickY >= y && clickY <= y + h) {
      selectFace(i);
      break;
    }
  }
});

function renderFaceSelectorStrip() {
  const faces = currentAnalysisData?.faces || [];
  if (faces.length <= 1) {
    faceSelectorContainer.classList.add('hidden');
    return;
  }
  faceSelectorContainer.classList.remove('hidden');
  faceCountBadge.textContent = `${faces.length} ${faces.length === 1 ? 'face' : 'faces'} analyzed`;
  faceSelectorStrip.innerHTML = '';

  faces.forEach((f, idx) => {
    const btn = document.createElement('button');
    btn.type = 'button';
    const isSel = idx === selectedFaceIndex;
    btn.setAttribute('aria-pressed', isSel);
    btn.innerHTML = `<img alt="" src="${f.aligned_face_b64}">Face ${idx + 1} · ${f.predicted_age.toFixed(1)} yrs`;
    btn.addEventListener('click', () => selectFace(idx));
    faceSelectorStrip.appendChild(btn);
  });
}

function selectFace(idx) {
  if (!currentAnalysisData || !currentAnalysisData.faces[idx]) return;
  selectedFaceIndex = idx;
  renderPhotoCanvas();
  renderFaceSelectorStrip();

  const face = currentAnalysisData.faces[idx];
  window.gnmSelect?.(face, idx, loadedOriginalImg);
  valPredictedAge.textContent = face.predicted_age.toFixed(1);
  valFaceConf.textContent = face.is_fallback
    ? 'Direct full-image crop (pre-aligned fallback)'
    : `Face Detection Confidence: ${(face.confidence * 100).toFixed(1)}%`;
  inferenceTimeBadge.textContent = `ViT Inference: ${face.inference_ms} ms (${face.device.toUpperCase()})`;

  chronoAgeInput.value = face.chronological_age ?? "";
  updateAgeGapUI(face.predicted_age);

  // Update Attention Viewer
  imgAlignedFace.src = face.aligned_face_b64;
  imgAttnHeatmap.src = face.attention_heatmap_b64;

  // Render Regional Attribution Bars
  renderRegionalAttribution(face.regional_attribution);

  // Update Telemetry Panel
  const detBadge = document.getElementById('tel-detector-badge');
  if (detBadge) {
    const detBackend = face.detector_backend || (detectorSelect ? detectorSelect.value : 'yunet');
    const detLabel = detBackend === 'retinaface' ? 'RetinaFace (118 MB)' : (detBackend === 'cropped' ? 'Pre-Cropped' : 'OpenCV YuNet (230 KB)');
    detBadge.textContent = `${detLabel} Eye-Aligned → 112×112 RGB`;
  }
  const [bx, by, bw, bh] = face.bbox;
  document.getElementById('tel-bbox').textContent = `${bw}×${bh} @ (${bx},${by})`;
  const ang = face.alignment_angle_deg ?? 0.0;
  document.getElementById('tel-angle').textContent = `${ang >= 0 ? '+' : ''}${ang.toFixed(2)}°`;
  document.getElementById('tel-iod').textContent = face.interocular_px ? `${face.interocular_px} px` : 'N/A';

  const lmGrid = document.getElementById('tel-landmarks-grid');
  if (face.landmarks) {
    lmGrid.innerHTML = `
      <div><span class="eyes">●</span> R-Eye: (${face.landmarks.right_eye[0]}, ${face.landmarks.right_eye[1]})</div>
      <div><span class="eyes">●</span> L-Eye: (${face.landmarks.left_eye[0]}, ${face.landmarks.left_eye[1]})</div>
      <div><span class="nose">●</span> Nose: (${face.landmarks.nose[0]}, ${face.landmarks.nose[1]})</div>
      <div><span class="mouth">●</span> Mouth: (${face.landmarks.right_mouth[0]}, ${face.landmarks.right_mouth[1]})–(${face.landmarks.left_mouth[0]}, ${face.landmarks.left_mouth[1]})</div>
    `;
  } else {
    lmGrid.innerHTML = `<div >Pre-cropped input (no landmarks needed)</div>`;
  }

  showMode(dropzone.dataset.mode);
  document.querySelectorAll('.tiles img').forEach(img => img.classList.add('hidden'));
  document.querySelectorAll('.mae-placeholder').forEach(el => el.classList.remove('hidden'));
  maeLossVal.textContent = maeTimeVal.textContent = '—';
  if (mobile) maeVisibleSub.textContent = '';
  triggerMAE(42);
}

chronoAgeInput.addEventListener('input', () => {
  const face = currentAnalysisData?.faces[selectedFaceIndex];
  if (!face) return;
  setAge(face, chronoAgeInput.valueAsNumber);
  updateAgeGapUI(face.predicted_age);
});

function updateAgeGapUI(predictedAge) {
  const age = currentAnalysisData.faces[selectedFaceIndex].chronological_age;
  ageGapGaugeWrapper.classList.toggle('hidden', age == null);
  if (age == null) {
    valAgeGap.textContent = '—';
    valAgeGapStatus.textContent = chronoAgeInput.validity.valid
      ? 'Enter an age to compare with the estimate.' : 'Enter an age from 1 to 120.';
    return;
  }
  const gap = ageDifference(predictedAge, age);
  valAgeGap.textContent = (gap > 0 ? '+' : '') + gap.toFixed(1) + ' yrs';
  valAgeGapStatus.textContent = gap === 0 ? 'The estimate matches the entered age.' :
    'The estimate is ' + (gap < 0 ? 'below' : 'above') + ' the entered age.';
  ageGapMarker.style.left = Math.max(0, Math.min(100, 50 + gap * 100 / 30)) + '%';
}

function renderRegionalAttribution(regions) {
  regionalBarsContainer.replaceChildren();
  for (const [zone, pct] of Object.entries(regions || {}).sort((a,b) => b[1] - a[1])) {
    const row = document.createElement('div');
    row.className = 'row';
    row.textContent = zone;
    const label = document.createElement('strong');
    label.textContent = pct.toFixed(1) + '%';
    row.append(label);
    const bar = document.createElement('progress');
    bar.max = 100;
    bar.value = pct;
    bar.setAttribute('aria-label', zone);
    regionalBarsContainer.append(row, bar);
  }
}

// Attention Heatmap Controls
heatmapOpacitySlider.addEventListener('input', (e) => {
  const val = parseInt(e.target.value, 10);
  imgAttnHeatmap.style.opacity = (val / 100).toFixed(2);
  heatmapOpacityLabel.textContent = `Heatmap: ${val}%`;
});

togglePatchGrid.addEventListener('change', (e) => {
  if (e.target.checked) {
    patchGridLayer.classList.remove('hidden');
  } else {
    patchGridLayer.classList.add('hidden');
  }
});

// MAE Controls
maeMaskSlider.addEventListener('input', (e) => {
  const pct = parseInt(e.target.value, 10);
  const maskedCount = Math.round((pct / 100) * 49);
  maeMaskRatioLabel.textContent = mobile ? `Mask ratio · ${pct}%` : `${pct}% (${maskedCount} / 49 patches masked)`;
  if (!mobile) maeVisibleSub.textContent = `Only ${100 - pct}% (${49 - maskedCount} patches) visible`;
  else if (!btnRunMae.disabled) updateMaskHint();
});

function updateMaskHint() {
  byId('mae-state').textContent = maeMaskSlider.value === maeVisibleSub.dataset.applied
    ? '' : 'Tap Reconstruct to apply the new ratio.';
}

btnRunMae.addEventListener('click', () => triggerMAE());
btnRerollMae.addEventListener('click', () => triggerMAE(Math.floor(Math.random() * 100000)));

async function triggerMAE(seed = null) {
  if (!currentAnalysisData) return;
  const face = currentAnalysisData.faces[selectedFaceIndex];
  if (!face) return;

  const request = ++reconstructionId;
  byId("mae-state").textContent = "Reconstructing…";
  btnRunMae.disabled = true;
  btnRerollMae.disabled = true;
  maeBtnText.textContent = 'Reconstructing…';

  try {
    const maskRatio = parseInt(maeMaskSlider.value, 10) / 100.0;
    const res = await fetch('/api/mae', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        aligned_face_b64: face.aligned_face_b64,
        mask_ratio: maskRatio,
        seed: seed,
      }),
    });
    if (!res.ok) {
      const err = await res.json();
      throw new Error(err.detail || 'MAE reconstruction failed');
    }
    const data = await res.json();
    if (request !== reconstructionId) return;
    if (!mobile) byId("mae-state").textContent = `Showing ${Math.round(maskRatio * 100)}% masking`;
    if (mobile) {
      maeVisibleSub.dataset.applied = String(Math.round(maskRatio * 100));
      updateMaskHint();
      maeVisibleSub.textContent = `${data.num_masked_patches} of ${data.total_patches} patches masked · ${data.num_visible_patches} visible`;
    }
    updateStatusPills(data.status);

    document.querySelectorAll('.mae-placeholder').forEach(el => el.classList.add('hidden'));
    const origEl = document.getElementById('mae-img-orig');
    const maskedEl = document.getElementById('mae-img-masked');
    const compEl = document.getElementById('mae-img-composite');
    const fullEl = document.getElementById('mae-img-full');

    origEl.src = data.original_b64;
    maskedEl.src = data.masked_input_b64;
    compEl.src = data.reconstructed_composite_b64;
    fullEl.src = data.reconstructed_full_b64;

    [origEl, maskedEl, compEl, fullEl].forEach(el => el.classList.remove('hidden'));
    maeLossVal.textContent = data.loss.toFixed(4);
    maeTimeVal.textContent = `${data.inference_ms} ms`;
  } catch (err) {
    if (request === reconstructionId) byId('mae-state').textContent = 'Reconstruction failed: ' + err.message;
  } finally {
    if (request !== reconstructionId) return;
    btnRunMae.disabled = false;
    btnRerollMae.disabled = false;
    maeBtnText.textContent = 'Reconstruct';
  }
}

// Initial status fetch & support ?autorun=1 query param for automated screenshot capture
refreshStatus().then(() => {
  if (params.get('autorun') === '1') {
    btnSample.click();
  }
});
