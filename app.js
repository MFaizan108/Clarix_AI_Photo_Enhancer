/**
 * Clarix — AI Photo Enhancer | Main Application Controller
 * Manages Studio UI, upload/samples, ONNX AI enhancement modes, real-time strength blending,
 * interactive Before/After split slider with zoom & pan, PWA installation, and HD Export/Share.
 */

import {
  ClarixAIEngine,
  getModelCacheSummary,
  clearModelCache
} from './ai-engine.js';
import { runInstantColorEnhance, COLOR_PRESETS } from './filters.js';
import { getBuiltInSamples } from './samples.js';

// ============================================================================
// DOM References
// ============================================================================
const dom = {
  runtimeBadge: document.getElementById('runtimeBadge'),
  runtimeLabel: document.getElementById('runtimeLabel'),
  installPwaBtn: document.getElementById('installPwaBtn'),

  uploadSection: document.getElementById('uploadSection'),
  dropZone: document.getElementById('dropZone'),
  fileInput: document.getElementById('fileInput'),
  sampleThumbPortrait: document.getElementById('sampleThumbPortrait'),
  sampleThumbCity: document.getElementById('sampleThumbCity'),

  studioSection: document.getElementById('studioSection'),
  changePhotoBtn: document.getElementById('changePhotoBtn'),
  fileNameLabel: document.getElementById('fileNameLabel'),
  resolutionLabel: document.getElementById('resolutionLabel'),
  safetyNotice: document.getElementById('safetyNotice'),
  safetyNoticeText: document.getElementById('safetyNoticeText'),

  zoomOutBtn: document.getElementById('zoomOutBtn'),
  zoomInBtn: document.getElementById('zoomInBtn'),
  zoom2xBtn: document.getElementById('zoom2xBtn'),
  zoomResetBtn: document.getElementById('zoomResetBtn'),
  zoomPercentLabel: document.getElementById('zoomPercentLabel'),

  compareViewport: document.getElementById('compareViewport'),
  compareTransform: document.getElementById('compareTransform'),
  beforeCanvas: document.getElementById('beforeCanvas'),
  afterCanvas: document.getElementById('afterCanvas'),
  beforeClip: document.getElementById('beforeClip'),
  sliderDivider: document.getElementById('sliderDivider'),
  labelBefore: document.getElementById('labelBefore'),
  labelAfter: document.getElementById('labelAfter'),
  afterLabelText: document.getElementById('afterLabelText'),
  beforeDimBadge: document.getElementById('beforeDimBadge'),
  afterDimBadge: document.getElementById('afterDimBadge'),
  panHint: document.getElementById('panHint'),

  progressOverlay: document.getElementById('progressOverlay'),
  progressTitle: document.getElementById('progressTitle'),
  progressSubtitle: document.getElementById('progressSubtitle'),
  progressBarFill: document.getElementById('progressBarFill'),
  progressPercent: document.getElementById('progressPercent'),
  progressExtra: document.getElementById('progressExtra'),
  cancelProcessBtn: document.getElementById('cancelProcessBtn'),

  holdOriginalBtn: document.getElementById('holdOriginalBtn'),
  timingBadge: document.getElementById('timingBadge'),
  timingText: document.getElementById('timingText'),

  modeTabs: Array.from(document.querySelectorAll('.mode-tab')),
  upscaleOptions: document.getElementById('upscaleOptions'),
  faceOptions: document.getElementById('faceOptions'),
  colorOptions: document.getElementById('colorOptions'),
  scaleButtons: Array.from(document.querySelectorAll('[data-scale]')),
  faceUpscaleBg: document.getElementById('faceUpscaleBg'),
  presetChips: Array.from(document.querySelectorAll('[data-preset]')),

  strengthSlider: document.getElementById('strengthSlider'),
  strengthValue: document.getElementById('strengthValue'),
  enhanceBtn: document.getElementById('enhanceBtn'),
  enhanceBtnText: document.getElementById('enhanceBtnText'),

  exportDimTag: document.getElementById('exportDimTag'),
  formatButtons: Array.from(document.querySelectorAll('[data-format]')),
  downloadBtn: document.getElementById('downloadBtn'),
  shareBtn: document.getElementById('shareBtn'),
  shareBtnText: document.getElementById('shareBtnText'),

  cacheDot: document.getElementById('cacheDot'),
  cacheStatusText: document.getElementById('cacheStatusText'),
  clearCacheBtn: document.getElementById('clearCacheBtn'),
  toastContainer: document.getElementById('toastContainer')
};

// ============================================================================
// Application State
// ============================================================================
const engine = new ClarixAIEngine();

const state = {
  fileName: 'photo.jpg',
  originalCanvas: null,      // Original loaded photo canvas
  rawEnhancedCanvas: null,   // Full 100% enhanced canvas from AI / WebGL
  hasEnhanced: false,
  isProcessing: false,
  abortController: null,

  mode: 'upscale',           // 'upscale' | 'face' | 'color'
  scale: 2,                  // 2 | 4 (2x HD default for fast WASM speed)
  colorPreset: 'studio',     // 'studio' | 'vivid' | 'denoise' | 'crisp'
  strength: 100,             // 0..100 (75% default when Face Enhance is active)
  exportFormat: 'png',       // 'png' | 'jpeg'

  splitPercent: 50,          // 0..100
  savedSplitBeforeHold: null,
  zoom: 1,                   // 1..6
  panX: 0,
  panY: 0,

  deferredInstallPrompt: null
};

// ============================================================================
// Utilities & Toasts
// ============================================================================
function showToast(message, type = 'info', durationMs = 3800) {
  const el = document.createElement('div');
  el.className = `toast toast-${type}`;
  el.textContent = message;
  dom.toastContainer.appendChild(el);
  setTimeout(() => {
    el.style.opacity = '0';
    el.style.transition = 'opacity 0.25s ease';
    setTimeout(() => el.remove(), 260);
  }, durationMs);
}

function clamp(v, min, max) {
  return Math.max(min, Math.min(max, v));
}

function stripExtension(name) {
  return name.replace(/\.[^/.]+$/, '') || 'clarix_photo';
}

function disposeOffscreen(canvas) {
  if (canvas) {
    canvas.width = 0;
    canvas.height = 0;
  }
}

// ============================================================================
// Initialization
// ============================================================================
async function boot() {
  registerServiceWorker();
  setupPwaInstall();
  initBuiltInSamples();
  bindEvents();
  updateEnhanceButtonLabel();

  const caps = await engine.init();
  if (caps.webgpu) {
    dom.runtimeBadge.classList.add('is-webgpu');
    dom.runtimeLabel.textContent = 'WebGPU Active';
  } else {
    dom.runtimeBadge.classList.add('is-wasm');
    dom.runtimeLabel.textContent = 'WASM CPU Mode';
  }

  // Update Share button label if native file sharing isn't supported (desktop fallback -> Copy)
  if (!navigator.share) {
    dom.shareBtnText.textContent = 'Copy';
    dom.shareBtn.title = 'Copy HD image to clipboard';
  }

  await refreshCacheStatus();
}

function registerServiceWorker() {
  if ('serviceWorker' in navigator && (location.protocol === 'https:' || location.hostname === 'localhost' || location.hostname === '127.0.0.1')) {
    navigator.serviceWorker.register('./sw.js', { scope: './' }).catch(() => {
      // Non-fatal in restricted local previews
    });
  }
}

function setupPwaInstall() {
  window.addEventListener('beforeinstallprompt', (e) => {
    e.preventDefault();
    state.deferredInstallPrompt = e;
    dom.installPwaBtn.classList.remove('hidden');
  });

  dom.installPwaBtn.addEventListener('click', async () => {
    if (!state.deferredInstallPrompt) return;
    state.deferredInstallPrompt.prompt();
    const { outcome } = await state.deferredInstallPrompt.userChoice;
    if (outcome === 'accepted') {
      dom.installPwaBtn.classList.add('hidden');
      showToast('Clarix installed to your device!', 'success');
    }
    state.deferredInstallPrompt = null;
  });
}

function initBuiltInSamples() {
  const samples = getBuiltInSamples();
  dom.sampleThumbPortrait.src = samples.portrait.dataUrl;
  dom.sampleThumbCity.src = samples.city.dataUrl;

  document.querySelectorAll('.sample-card').forEach((card) => {
    card.addEventListener('click', () => {
      const key = card.dataset.sample;
      const sample = samples[key];
      if (!sample) return;
      loadCanvasIntoStudio(sample.canvas, sample.name);
      // Suggest ideal mode for the chosen sample while keeping everything editable
      if (key === 'city') {
        selectMode('upscale');
      }
      showToast(`Loaded sample "${sample.name}" — tap Enhance to see the AI magic!`, 'info');
    });
  });
}

async function refreshCacheStatus() {
  const summary = await getModelCacheSummary();
  if (summary.count > 0) {
    dom.cacheDot.classList.add('has-cache');
    const namesText = summary.names.length ? summary.names.join(' + ') : `${summary.count} model(s)`;
    dom.cacheStatusText.textContent = `Cached offline: ${namesText} (${summary.totalMB.toFixed(1)} MB)`;
    dom.clearCacheBtn.classList.remove('hidden');
  } else {
    dom.cacheDot.classList.remove('has-cache');
    dom.cacheStatusText.textContent = 'No AI models cached yet (downloads on first run)';
    dom.clearCacheBtn.classList.add('hidden');
  }
}

// ============================================================================
// Image Loading
// ============================================================================
async function handleFileSelection(file) {
  if (!file) return;
  if (!/^image\/(jpeg|png|webp)$/i.test(file.type)) {
    showToast('Please select a JPG, PNG, or WebP photo.', 'error');
    return;
  }

  try {
    let sourceWidth = 0;
    let sourceHeight = 0;
    const canvas = document.createElement('canvas');

    if (typeof createImageBitmap === 'function') {
      // createImageBitmap automatically respects EXIF orientation on mobile cameras
      const bitmap = await createImageBitmap(file);
      sourceWidth = bitmap.width;
      sourceHeight = bitmap.height;
      canvas.width = sourceWidth;
      canvas.height = sourceHeight;
      canvas.getContext('2d').drawImage(bitmap, 0, 0);
      bitmap.close();
    } else {
      const url = URL.createObjectURL(file);
      try {
        const img = await new Promise((resolve, reject) => {
          const el = new Image();
          el.onload = () => resolve(el);
          el.onerror = () => reject(new Error('Failed to decode image'));
          el.src = url;
        });
        sourceWidth = img.naturalWidth;
        sourceHeight = img.naturalHeight;
        canvas.width = sourceWidth;
        canvas.height = sourceHeight;
        canvas.getContext('2d').drawImage(img, 0, 0);
      } finally {
        URL.revokeObjectURL(url);
      }
    }

    loadCanvasIntoStudio(canvas, file.name);
  } catch (err) {
    console.error(err);
    showToast('Could not read that image file. Try another JPG, PNG, or WebP.', 'error');
  }
}

function loadCanvasIntoStudio(sourceCanvas, fileName) {
  if (state.isProcessing) cancelEnhancement();

  disposeOffscreen(state.originalCanvas);
  disposeOffscreen(state.rawEnhancedCanvas);

  const origCopy = document.createElement('canvas');
  origCopy.width = sourceCanvas.width;
  origCopy.height = sourceCanvas.height;
  origCopy.getContext('2d').drawImage(sourceCanvas, 0, 0);

  state.originalCanvas = origCopy;
  state.rawEnhancedCanvas = null;
  state.hasEnhanced = false;
  state.fileName = fileName;

  // Initialize both preview canvases to the original image until enhanced
  dom.beforeCanvas.width = origCopy.width;
  dom.beforeCanvas.height = origCopy.height;
  dom.beforeCanvas.getContext('2d').drawImage(origCopy, 0, 0);

  dom.afterCanvas.width = origCopy.width;
  dom.afterCanvas.height = origCopy.height;
  dom.afterCanvas.getContext('2d').drawImage(origCopy, 0, 0);

  dom.fileNameLabel.textContent = fileName;
  dom.resolutionLabel.textContent = `${origCopy.width} × ${origCopy.height}`;
  dom.beforeDimBadge.textContent = `${origCopy.width}×${origCopy.height}`;
  dom.afterDimBadge.textContent = 'Ready';
  dom.afterLabelText.textContent = 'Preview';
  dom.exportDimTag.textContent = 'Ready after enhance';
  dom.exportDimTag.className = 'card-tag muted';

  dom.safetyNotice.classList.add('hidden');
  dom.timingBadge.classList.add('hidden');
  dom.downloadBtn.disabled = true;
  dom.shareBtn.disabled = true;
  dom.holdOriginalBtn.disabled = true;

  // Switch views
  dom.uploadSection.classList.add('hidden');
  dom.studioSection.classList.remove('hidden');

  resetView();
  setSplitPercent(50);
}

// ============================================================================
// Enhancement Modes & Execution
// ============================================================================
function setStrength(val) {
  state.strength = clamp(Math.round(val), 0, 100);
  dom.strengthSlider.value = String(state.strength);
  dom.strengthValue.textContent = `${state.strength}%`;
  renderBlendedOutput();
}

function selectMode(mode) {
  state.mode = mode;
  dom.modeTabs.forEach((tab) => {
    const active = tab.dataset.mode === mode;
    tab.classList.toggle('active', active);
    tab.setAttribute('aria-selected', String(active));
  });

  dom.upscaleOptions.classList.toggle('hidden', mode !== 'upscale');
  dom.faceOptions.classList.toggle('hidden', mode !== 'face');
  dom.colorOptions.classList.toggle('hidden', mode !== 'color');

  // Default Face Enhance strength to 75% for natural pores/beard texture without waxy look
  setStrength(mode === 'face' ? 75 : 100);
  updateEnhanceButtonLabel();
}

function updateEnhanceButtonLabel() {
  if (state.mode === 'upscale') {
    dom.enhanceBtnText.textContent = `Enhance ${state.scale}× HD`;
  } else if (state.mode === 'face') {
    dom.enhanceBtnText.textContent = 'Restore Face & Portrait';
  } else {
    const presetLabel = COLOR_PRESETS[state.colorPreset]?.label || 'Auto Studio';
    dom.enhanceBtnText.textContent = `Apply ${presetLabel} (<1s)`;
  }
}

function updateProgressUI({ percent = 0, title = 'Enhancing…', subtitle = '', extra = '' }) {
  const clamped = clamp(Math.round(percent), 0, 100);
  dom.progressTitle.textContent = title;
  dom.progressSubtitle.textContent = subtitle;
  dom.progressBarFill.style.width = `${clamped}%`;
  dom.progressPercent.textContent = `${clamped}%`;
  dom.progressExtra.textContent = extra;
}

function cancelEnhancement() {
  if (state.abortController) {
    state.abortController.abort();
    state.abortController = null;
  }
}

async function runEnhancement() {
  if (!state.originalCanvas || state.isProcessing) return;

  state.isProcessing = true;
  state.abortController = new AbortController();
  const signal = state.abortController.signal;

  dom.enhanceBtn.disabled = true;
  dom.changePhotoBtn.disabled = true;
  dom.progressOverlay.classList.remove('hidden');
  dom.safetyNotice.classList.add('hidden');

  const t0 = performance.now();

  try {
    let resultCanvas = null;
    let engineLabel = '';
    let safetyInfo = null;

    if (state.mode === 'color') {
      updateProgressUI({
        percent: 40,
        title: 'Applying Instant Studio Color…',
        subtitle: 'Running GPU bilateral denoise, auto balance & sharpen',
        extra: 'WebGL Offline'
      });
      await new Promise((r) => requestAnimationFrame(r));

      const res = runInstantColorEnhance(state.originalCanvas, state.colorPreset);
      resultCanvas = res.canvas;
      engineLabel = res.engine;
      updateProgressUI({ percent: 100, title: 'Done', subtitle: '', extra: engineLabel });
    } else if (state.mode === 'upscale') {
      const res = await engine.runUpscale(state.originalCanvas, {
        targetScale: state.scale,
        signal,
        onProgress: updateProgressUI
      });
      resultCanvas = res.canvas;
      engineLabel = res.provider === 'webgpu' ? 'WebGPU' : 'WASM';
      safetyInfo = res.safetyInfo;
      updateRuntimePill(res.provider);
    } else if (state.mode === 'face') {
      const res = await engine.runFaceEnhance(state.originalCanvas, {
        upscaleBackground: Boolean(dom.faceUpscaleBg?.checked),
        signal,
        onProgress: updateProgressUI
      });
      resultCanvas = res.canvas;
      engineLabel = res.provider === 'webgpu' ? 'WebGPU' : 'WASM';
      safetyInfo = res.safetyInfo;
      updateRuntimePill(res.provider);
    }

    if (!resultCanvas) return;

    const elapsedSec = ((performance.now() - t0) / 1000).toFixed(2);

    // Replace previous enhanced buffer cleanly
    disposeOffscreen(state.rawEnhancedCanvas);
    state.rawEnhancedCanvas = resultCanvas;
    state.hasEnhanced = true;

    // Show safety guard notice if oversized image was auto-downscaled before AI inference
    if (safetyInfo && safetyInfo.wasDownscaled) {
      dom.safetyNoticeText.textContent =
        `Memory Guard: Input (${safetyInfo.originalWidth}×${safetyInfo.originalHeight}) was safely resized to ${safetyInfo.safeWidth}×${safetyInfo.safeHeight} before AI inference to protect device RAM.`;
      dom.safetyNotice.classList.remove('hidden');
    }

    // Match beforeCanvas resolution to the enhanced output for razor-sharp split comparison
    dom.beforeCanvas.width = resultCanvas.width;
    dom.beforeCanvas.height = resultCanvas.height;
    const bctx = dom.beforeCanvas.getContext('2d');
    bctx.imageSmoothingEnabled = true;
    bctx.imageSmoothingQuality = 'medium';
    bctx.drawImage(state.originalCanvas, 0, 0, resultCanvas.width, resultCanvas.height);

    // Render blended After output using current Strength slider
    renderBlendedOutput();

    // Update UI metadata & enable Export/Share
    const origW = state.originalCanvas.width;
    const origH = state.originalCanvas.height;
    dom.resolutionLabel.textContent = `${origW}×${origH} → ${resultCanvas.width}×${resultCanvas.height}`;
    dom.beforeDimBadge.textContent = `${origW}×${origH}`;
    dom.afterDimBadge.textContent = `${resultCanvas.width}×${resultCanvas.height}`;
    dom.afterLabelText.textContent = state.mode === 'color' ? 'After Studio' : 'After HD';

    dom.exportDimTag.textContent = `${resultCanvas.width} × ${resultCanvas.height}px`;
    dom.exportDimTag.className = 'card-tag ready';
    dom.timingText.textContent = `Enhanced in ${elapsedSec}s • ${engineLabel}`;
    dom.timingBadge.classList.remove('hidden');

    dom.downloadBtn.disabled = false;
    dom.shareBtn.disabled = false;
    dom.holdOriginalBtn.disabled = false;

    // Subtle reveal animation: sweep slider from 30% to 50% if user hasn't moved it
    setSplitPercent(state.splitPercent);
    await refreshCacheStatus();
    showToast(`Enhanced to ${resultCanvas.width}×${resultCanvas.height} in ${elapsedSec}s (${engineLabel})`, 'success');
  } catch (err) {
    if (err?.name === 'AbortError') {
      showToast('Enhancement cancelled.', 'info');
    } else {
      console.error('[Clarix] Enhancement error:', err);
      showToast(err?.message || 'Enhancement failed. Try Instant Color & Denoise or a smaller photo.', 'error', 5500);
    }
  } finally {
    state.isProcessing = false;
    state.abortController = null;
    dom.enhanceBtn.disabled = false;
    dom.changePhotoBtn.disabled = false;
    dom.progressOverlay.classList.add('hidden');
  }
}

function updateRuntimePill(provider) {
  dom.runtimeBadge.classList.remove('is-webgpu', 'is-wasm');
  if (provider === 'webgpu') {
    dom.runtimeBadge.classList.add('is-webgpu');
    dom.runtimeLabel.textContent = 'WebGPU Active';
  } else {
    dom.runtimeBadge.classList.add('is-wasm');
    dom.runtimeLabel.textContent = 'WASM CPU Mode';
  }
}

/**
 * Real-time blend (0% to 100%) between Original and Enhanced result on afterCanvas.
 */
function renderBlendedOutput() {
  if (!state.hasEnhanced || !state.rawEnhancedCanvas || !state.originalCanvas) return;

  const w = state.rawEnhancedCanvas.width;
  const h = state.rawEnhancedCanvas.height;
  if (dom.afterCanvas.width !== w || dom.afterCanvas.height !== h) {
    dom.afterCanvas.width = w;
    dom.afterCanvas.height = h;
  }

  const ctx = dom.afterCanvas.getContext('2d');
  const alpha = clamp(state.strength / 100, 0, 1);

  ctx.globalAlpha = 1;
  ctx.clearRect(0, 0, w, h);

  if (alpha < 1) {
    ctx.imageSmoothingEnabled = true;
    ctx.imageSmoothingQuality = 'high';
    ctx.drawImage(state.originalCanvas, 0, 0, w, h);
  }
  if (alpha > 0) {
    ctx.globalAlpha = alpha;
    ctx.drawImage(state.rawEnhancedCanvas, 0, 0);
  }
  ctx.globalAlpha = 1;
}

// ============================================================================
// Interactive Split-Screen Slider + Zoom & Pan Engine
// ============================================================================
function setSplitPercent(pct) {
  state.splitPercent = clamp(pct, 0, 100);
  dom.sliderDivider.style.left = `${state.splitPercent}%`;
  dom.sliderDivider.setAttribute('aria-valuenow', String(Math.round(state.splitPercent)));
  syncClipPathToDivider();

  // Gently fade labels if the divider overlaps them
  dom.labelBefore.style.opacity = state.splitPercent < 14 ? '0.2' : '1';
  dom.labelAfter.style.opacity = state.splitPercent > 86 ? '0.2' : '1';
}

/**
 * Aligns `beforeClip` pixel-accurately with `sliderDivider` even when zoomed & panned.
 */
function syncClipPathToDivider() {
  const vpRect = dom.compareViewport.getBoundingClientRect();
  const tfRect = dom.compareTransform.getBoundingClientRect();
  if (vpRect.width <= 0 || tfRect.width <= 0) {
    dom.beforeClip.style.clipPath = `inset(0 ${100 - state.splitPercent}% 0 0)`;
    return;
  }

  const dividerScreenX = vpRect.left + (state.splitPercent / 100) * vpRect.width;
  const localPct = clamp(((dividerScreenX - tfRect.left) / tfRect.width) * 100, 0, 100);
  dom.beforeClip.style.clipPath = `inset(0 ${(100 - localPct).toFixed(3)}% 0 0)`;
}

function applyTransform() {
  const vpRect = dom.compareViewport.getBoundingClientRect();
  const maxPanX = ((state.zoom - 1) * vpRect.width) * 0.55;
  const maxPanY = ((state.zoom - 1) * vpRect.height) * 0.55;

  state.panX = clamp(state.panX, -maxPanX, maxPanX);
  state.panY = clamp(state.panY, -maxPanY, maxPanY);

  dom.compareTransform.style.transform = `translate3d(${state.panX}px, ${state.panY}px, 0) scale(${state.zoom})`;
  dom.zoomPercentLabel.textContent = `${Math.round(state.zoom * 100)}%`;

  const isZoomed = state.zoom > 1.01;
  dom.compareViewport.classList.toggle('can-pan', isZoomed);
  dom.panHint.classList.toggle('hidden', !isZoomed);

  syncClipPathToDivider();
}

function setZoom(newZoom) {
  state.zoom = clamp(newZoom, 1, 6);
  if (state.zoom <= 1.01) {
    state.zoom = 1;
    state.panX = 0;
    state.panY = 0;
  }
  applyTransform();
}

function resetView() {
  state.zoom = 1;
  state.panX = 0;
  state.panY = 0;
  applyTransform();
}

function setupComparisonInteractions() {
  let draggingSlider = false;
  let panning = false;
  let panStartX = 0;
  let panStartY = 0;
  let panOriginX = 0;
  let panOriginY = 0;

  // Multi-touch pinch zoom state
  const activePointers = new Map();
  let pinchStartDist = 0;
  let pinchStartZoom = 1;

  const updateSplitFromClientX = (clientX) => {
    const rect = dom.compareViewport.getBoundingClientRect();
    if (rect.width <= 0) return;
    const pct = ((clientX - rect.left) / rect.width) * 100;
    setSplitPercent(pct);
  };

  // Dragging directly on the divider/handle always controls the split slider
  dom.sliderDivider.addEventListener('pointerdown', (e) => {
    e.stopPropagation();
    draggingSlider = true;
    dom.sliderDivider.classList.add('is-dragging');
    dom.sliderDivider.setPointerCapture(e.pointerId);
    updateSplitFromClientX(e.clientX);
  });

  dom.sliderDivider.addEventListener('pointermove', (e) => {
    if (!draggingSlider) return;
    updateSplitFromClientX(e.clientX);
  });

  const endSliderDrag = (e) => {
    if (!draggingSlider) return;
    draggingSlider = false;
    dom.sliderDivider.classList.remove('is-dragging');
    try { dom.sliderDivider.releasePointerCapture(e.pointerId); } catch {}
  };
  dom.sliderDivider.addEventListener('pointerup', endSliderDrag);
  dom.sliderDivider.addEventListener('pointercancel', endSliderDrag);

  // Keyboard accessibility for split slider
  dom.sliderDivider.addEventListener('keydown', (e) => {
    const step = e.shiftKey ? 10 : 2;
    if (e.key === 'ArrowLeft') {
      e.preventDefault();
      setSplitPercent(state.splitPercent - step);
    } else if (e.key === 'ArrowRight') {
      e.preventDefault();
      setSplitPercent(state.splitPercent + step);
    }
  });

  // Viewport pointer handling: pan when zoomed, slide when at 1x, pinch with 2 fingers
  dom.compareViewport.addEventListener('pointerdown', (e) => {
    if (e.target === dom.sliderDivider || dom.progressOverlay.contains(e.target)) return;
    activePointers.set(e.pointerId, { x: e.clientX, y: e.clientY });

    if (activePointers.size === 2) {
      panning = false;
      draggingSlider = false;
      const pts = Array.from(activePointers.values());
      pinchStartDist = Math.hypot(pts[0].x - pts[1].x, pts[0].y - pts[1].y);
      pinchStartZoom = state.zoom;
      return;
    }

    if (state.zoom > 1.01) {
      panning = true;
      panStartX = e.clientX;
      panStartY = e.clientY;
      panOriginX = state.panX;
      panOriginY = state.panY;
      dom.compareViewport.classList.add('is-panning');
      dom.compareViewport.setPointerCapture(e.pointerId);
    } else {
      draggingSlider = true;
      dom.sliderDivider.classList.add('is-dragging');
      dom.compareViewport.setPointerCapture(e.pointerId);
      updateSplitFromClientX(e.clientX);
    }
  });

  dom.compareViewport.addEventListener('pointermove', (e) => {
    if (activePointers.has(e.pointerId)) {
      activePointers.set(e.pointerId, { x: e.clientX, y: e.clientY });
    }

    if (activePointers.size === 2 && pinchStartDist > 0) {
      const pts = Array.from(activePointers.values());
      const dist = Math.hypot(pts[0].x - pts[1].x, pts[0].y - pts[1].y);
      setZoom(pinchStartZoom * (dist / pinchStartDist));
      return;
    }

    if (panning) {
      state.panX = panOriginX + (e.clientX - panStartX);
      state.panY = panOriginY + (e.clientY - panStartY);
      applyTransform();
    } else if (draggingSlider) {
      updateSplitFromClientX(e.clientX);
    }
  });

  const endViewportPointer = (e) => {
    activePointers.delete(e.pointerId);
    if (activePointers.size < 2) pinchStartDist = 0;

    if (panning) {
      panning = false;
      dom.compareViewport.classList.remove('is-panning');
    }
    if (draggingSlider) {
      draggingSlider = false;
      dom.sliderDivider.classList.remove('is-dragging');
    }
  };

  dom.compareViewport.addEventListener('pointerup', endViewportPointer);
  dom.compareViewport.addEventListener('pointercancel', endViewportPointer);

  // Desktop scroll-wheel zoom
  dom.compareViewport.addEventListener('wheel', (e) => {
    if (!state.originalCanvas) return;
    e.preventDefault();
    const factor = e.deltaY < 0 ? 1.18 : 0.85;
    setZoom(state.zoom * factor);
  }, { passive: false });

  // Double-click / double-tap toggles 1x <-> 2.5x inspection zoom
  dom.compareViewport.addEventListener('dblclick', (e) => {
    if (e.target === dom.sliderDivider) return;
    setZoom(state.zoom > 1.2 ? 1 : 2.5);
  });

  window.addEventListener('resize', () => {
    if (state.originalCanvas) applyTransform();
  });
}

// ============================================================================
// Export & Web Share API
// ============================================================================
async function exportCurrentBlob() {
  const mime = state.exportFormat === 'jpeg' ? 'image/jpeg' : 'image/png';
  const ext = state.exportFormat === 'jpeg' ? 'jpg' : 'png';
  const quality = state.exportFormat === 'jpeg' ? 0.95 : undefined;
  const exportName = `${stripExtension(state.fileName)}_clarix_hd.${ext}`;

  const blob = await new Promise((resolve, reject) => {
    dom.afterCanvas.toBlob(
      (b) => (b ? resolve(b) : reject(new Error('Failed to encode image'))),
      mime,
      quality
    );
  });

  return { blob, mime, exportName };
}

async function handleDownload() {
  if (!state.hasEnhanced) return;
  try {
    const { blob, exportName } = await exportCurrentBlob();
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    a.download = exportName;
    document.body.appendChild(a);
    a.click();
    a.remove();
    setTimeout(() => URL.revokeObjectURL(url), 1500);
    showToast(`Saved ${exportName}`, 'success');
  } catch (err) {
    console.error(err);
    showToast('Download failed. Please try again.', 'error');
  }
}

async function handleShare() {
  if (!state.hasEnhanced) return;
  try {
    const { blob, mime, exportName } = await exportCurrentBlob();
    const file = new File([blob], exportName, { type: mime });

    if (navigator.share && navigator.canShare && navigator.canShare({ files: [file] })) {
      await navigator.share({
        title: 'Enhanced with Clarix AI',
        text: 'Restored to HD on-device with Clarix AI Photo Enhancer.',
        files: [file]
      });
      return;
    }

    // Desktop fallback: Copy lossless PNG to clipboard if supported
    if (navigator.clipboard && typeof window.ClipboardItem === 'function') {
      const pngBlob = mime === 'image/png'
        ? blob
        : await new Promise((res) => dom.afterCanvas.toBlob(res, 'image/png'));
      await navigator.clipboard.write([new window.ClipboardItem({ 'image/png': pngBlob })]);
      showToast('HD image copied to clipboard!', 'success');
      return;
    }

    // Final fallback: trigger direct download
    await handleDownload();
  } catch (err) {
    if (err?.name !== 'AbortError') {
      console.error(err);
      showToast('Share unavailable in this browser — use Download HD Image instead.', 'info');
    }
  }
}

// ============================================================================
// Event Binding
// ============================================================================
function bindEvents() {
  // Upload zone click & keyboard
  dom.dropZone.addEventListener('click', () => dom.fileInput.click());
  dom.dropZone.addEventListener('keydown', (e) => {
    if (e.key === 'Enter' || e.key === ' ') {
      e.preventDefault();
      dom.fileInput.click();
    }
  });

  dom.fileInput.addEventListener('change', (e) => {
    const file = e.target.files?.[0];
    if (file) handleFileSelection(file);
    dom.fileInput.value = '';
  });

  // Drag-and-drop on dropZone AND anywhere on window when in studio
  ['dragenter', 'dragover'].forEach((evt) => {
    dom.dropZone.addEventListener(evt, (e) => {
      e.preventDefault();
      dom.dropZone.classList.add('drag-over');
    });
  });

  ['dragleave', 'drop'].forEach((evt) => {
    dom.dropZone.addEventListener(evt, (e) => {
      e.preventDefault();
      dom.dropZone.classList.remove('drag-over');
    });
  });

  dom.dropZone.addEventListener('drop', (e) => {
    const file = e.dataTransfer?.files?.[0];
    if (file) handleFileSelection(file);
  });

  window.addEventListener('dragover', (e) => e.preventDefault());
  window.addEventListener('drop', (e) => {
    e.preventDefault();
    if (!dom.studioSection.classList.contains('hidden')) {
      const file = e.dataTransfer?.files?.[0];
      if (file) handleFileSelection(file);
    }
  });

  // Paste image directly from clipboard (Ctrl+V)
  window.addEventListener('paste', (e) => {
    const item = Array.from(e.clipboardData?.items || []).find((i) => i.type.startsWith('image/'));
    if (item) {
      const file = item.getAsFile();
      if (file) handleFileSelection(file);
    }
  });

  // Return to Upload / Choose new photo
  dom.changePhotoBtn.addEventListener('click', () => {
    if (state.isProcessing) return;
    dom.fileInput.click();
  });

  // Mode Tabs
  dom.modeTabs.forEach((tab) => {
    tab.addEventListener('click', () => {
      if (state.isProcessing) return;
      selectMode(tab.dataset.mode);
    });
  });

  // Scale Toggle (2x / 4x)
  dom.scaleButtons.forEach((btn) => {
    btn.addEventListener('click', () => {
      if (state.isProcessing) return;
      state.scale = Number(btn.dataset.scale);
      dom.scaleButtons.forEach((b) => b.classList.toggle('active', b === btn));
      updateEnhanceButtonLabel();
    });
  });

  // Instant Color Presets
  dom.presetChips.forEach((chip) => {
    chip.addEventListener('click', () => {
      if (state.isProcessing) return;
      state.colorPreset = chip.dataset.preset;
      dom.presetChips.forEach((c) => c.classList.toggle('active', c === chip));
      updateEnhanceButtonLabel();
      // If user is already previewing an image in Color mode, apply instantaneously
      if (state.originalCanvas && state.mode === 'color') {
        runEnhancement();
      }
    });
  });

  // Real-time Enhancement Strength slider
  dom.strengthSlider.addEventListener('input', () => {
    state.strength = Number(dom.strengthSlider.value);
    dom.strengthValue.textContent = `${state.strength}%`;
    renderBlendedOutput();
  });

  // Enhance & Cancel
  dom.enhanceBtn.addEventListener('click', runEnhancement);
  dom.cancelProcessBtn.addEventListener('click', cancelEnhancement);

  // Zoom controls
  dom.zoomInBtn.addEventListener('click', () => setZoom(state.zoom * 1.35));
  dom.zoomOutBtn.addEventListener('click', () => setZoom(state.zoom / 1.35));
  dom.zoom2xBtn.addEventListener('click', () => setZoom(state.zoom >= 1.95 && state.zoom <= 2.05 ? 4 : 2));
  dom.zoomResetBtn.addEventListener('click', resetView);

  // Hold for Original button
  const startHoldOriginal = () => {
    if (!state.hasEnhanced) return;
    state.savedSplitBeforeHold = state.splitPercent;
    setSplitPercent(100);
  };
  const endHoldOriginal = () => {
    if (state.savedSplitBeforeHold !== null) {
      setSplitPercent(state.savedSplitBeforeHold);
      state.savedSplitBeforeHold = null;
    }
  };
  dom.holdOriginalBtn.addEventListener('pointerdown', startHoldOriginal);
  dom.holdOriginalBtn.addEventListener('pointerup', endHoldOriginal);
  dom.holdOriginalBtn.addEventListener('pointerleave', endHoldOriginal);
  dom.holdOriginalBtn.addEventListener('pointercancel', endHoldOriginal);

  // Export Format Toggle
  dom.formatButtons.forEach((btn) => {
    btn.addEventListener('click', () => {
      state.exportFormat = btn.dataset.format;
      dom.formatButtons.forEach((b) => b.classList.toggle('active', b === btn));
    });
  });

  // Download & Share
  dom.downloadBtn.addEventListener('click', handleDownload);
  dom.shareBtn.addEventListener('click', handleShare);

  // Clear local model cache
  dom.clearCacheBtn.addEventListener('click', async () => {
    await clearModelCache();
    engine.sessions.clear();
    await refreshCacheStatus();
    showToast('Local AI model cache cleared.', 'info');
  });

  setupComparisonInteractions();
}

boot();
