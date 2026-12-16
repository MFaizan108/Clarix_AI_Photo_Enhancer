/**
 * Clarix — AI Photo Enhancer | Main Application Controller
 * Auto-enhances photos immediately upon upload or sample selection using Smart HD & Face Restore,
 * provides interactive Before/After split comparison with zoom & pan, real-time strength blending,
 * Ultra 4x Upscale, Color & Light Fix, and 1-click HD export/share.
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
  focusDashCanvas: document.getElementById('focusDashCanvas'),
  focusDashScore: document.getElementById('focusDashScore'),
  focusDashBest: document.getElementById('focusDashBest'),
  focusDashCallout: document.getElementById('focusDashCallout'),
  focusDashCalloutText: document.getElementById('focusDashCalloutText'),
  cancelProcessBtn: document.getElementById('cancelProcessBtn'),

  holdOriginalBtn: document.getElementById('holdOriginalBtn'),
  timingBadge: document.getElementById('timingBadge'),
  timingText: document.getElementById('timingText'),

  modeTabs: Array.from(document.querySelectorAll('.mode-tab')),
  smartOptions: document.getElementById('smartOptions'),
  upscaleOptions: document.getElementById('upscaleOptions'),
  colorOptions: document.getElementById('colorOptions'),
  smartFaceToggle: document.getElementById('smartFaceToggle'),
  skinBrightenToggle: document.getElementById('skinBrightenToggle'),
  scaleButtons: Array.from(document.querySelectorAll('[data-scale]')),
  presetChips: Array.from(document.querySelectorAll('[data-preset]')),

  strengthSlider: document.getElementById('strengthSlider'),
  strengthValue: document.getElementById('strengthValue'),
  enhanceBtn: document.getElementById('enhanceBtn'),
  enhanceBtnText: document.getElementById('enhanceBtnText'),

  exportCard: document.getElementById('exportCard'),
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
  rawEnhancedCanvas: null,   // Full 100% enhanced canvas
  hasEnhanced: false,
  isProcessing: false,
  abortController: null,

  mode: 'smart',             // 'smart' | 'upscale' | 'color'
  scale: 4,                  // 2 | 4 (for Ultra 4x Upscale tab)
  colorPreset: 'studio',     // 'studio' | 'vivid' | 'denoise' | 'crisp'
  strength: 100,             // 0..100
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
function showToast(message, type = 'info', durationMs = 3600) {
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

  await engine.init();

  if (!navigator.share) {
    dom.shareBtnText.textContent = 'Copy';
    dom.shareBtn.title = 'Copy HD photo to clipboard';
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
      showToast('Clarix installed on your device!', 'success');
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
      loadCanvasIntoStudio(sample.canvas, sample.name, { autoEnhance: true });
    });
  });
}

async function refreshCacheStatus() {
  if (engine.serverStatus?.available) {
    dom.cacheDot.classList.add('has-cache');
    dom.cacheStatusText.textContent = 'High-Precision AI Server connected';
    dom.clearCacheBtn.classList.add('hidden');
    return;
  }

  const summary = await getModelCacheSummary();
  if (summary.count > 0) {
    dom.cacheDot.classList.add('has-cache');
    dom.cacheStatusText.textContent = 'AI Studio saved on-device for instant use';
    dom.clearCacheBtn.classList.remove('hidden');
  } else {
    dom.cacheDot.classList.remove('has-cache');
    dom.cacheStatusText.textContent = '100% private on-device AI Studio ready';
    dom.clearCacheBtn.classList.add('hidden');
  }
}

// ============================================================================
// Image Loading & Automatic Enhancement Trigger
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

    loadCanvasIntoStudio(canvas, file.name, { autoEnhance: true });
  } catch (err) {
    console.error(err);
    showToast('Could not read that photo. Please try another JPG, PNG, or WebP image.', 'error');
  }
}

function loadCanvasIntoStudio(sourceCanvas, fileName, { autoEnhance = true } = {}) {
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

  // Prepare canvases at original resolution while loading overlay runs
  dom.beforeCanvas.width = origCopy.width;
  dom.beforeCanvas.height = origCopy.height;
  dom.beforeCanvas.getContext('2d').drawImage(origCopy, 0, 0);

  dom.afterCanvas.width = origCopy.width;
  dom.afterCanvas.height = origCopy.height;
  dom.afterCanvas.getContext('2d').drawImage(origCopy, 0, 0);

  dom.fileNameLabel.textContent = fileName;
  dom.resolutionLabel.textContent = `${origCopy.width} × ${origCopy.height}`;
  dom.beforeDimBadge.textContent = `${origCopy.width}×${origCopy.height}`;
  dom.afterDimBadge.textContent = 'Enhancing…';
  dom.afterLabelText.textContent = 'After HD';

  dom.exportDimTag.textContent = 'Enhancing…';
  dom.exportDimTag.className = 'card-tag muted';
  dom.exportCard.classList.remove('is-ready');
  dom.downloadBtn.classList.remove('is-ready-highlight');

  dom.safetyNotice.classList.add('hidden');
  dom.timingBadge.classList.add('hidden');
  dom.downloadBtn.disabled = true;
  dom.shareBtn.disabled = true;
  dom.holdOriginalBtn.disabled = true;

  // Always default to Smart HD & Face Restore on fresh upload
  selectMode('smart');

  // Switch immediately to Studio view
  dom.uploadSection.classList.add('hidden');
  dom.studioSection.classList.remove('hidden');

  resetView();
  setSplitPercent(50);

  // Immediately begin automatic 1-step enhancement with zero extra clicks required
  if (autoEnhance) {
    requestAnimationFrame(() => {
      runEnhancement();
    });
  }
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

  dom.smartOptions.classList.toggle('hidden', mode !== 'smart');
  dom.upscaleOptions.classList.toggle('hidden', mode !== 'upscale');
  dom.colorOptions.classList.toggle('hidden', mode !== 'color');

  updateEnhanceButtonLabel();
}

function updateEnhanceButtonLabel() {
  if (state.mode === 'smart') {
    dom.enhanceBtnText.textContent = state.hasEnhanced ? 'Re-run Smart HD' : 'Enhance Smart HD';
  } else if (state.mode === 'upscale') {
    dom.enhanceBtnText.textContent = `Apply ${state.scale}× Ultra Upscale`;
  } else {
    const presetLabel = COLOR_PRESETS[state.colorPreset]?.label || 'Auto Studio';
    dom.enhanceBtnText.textContent = `Apply ${presetLabel}`;
  }
}

function updateProgressUI({ percent = 0, title = 'Preparing AI Studio...', subtitle = '', extra = '' }) {
  const clamped = clamp(Math.round(percent), 0, 100);
  dom.progressTitle.textContent = title;
  dom.progressSubtitle.textContent = subtitle;
  dom.progressBarFill.style.width = `${clamped}%`;
  dom.progressPercent.textContent = `${clamped}%`;
  dom.progressExtra.textContent = extra;
}

function cancelEnhancement() {
  focusDash.stop();
  if (state.abortController) {
    state.abortController.abort();
    state.abortController = null;
  }
}

// ============================================================================
// Focus Dash — Zero-Dependency Loading Modal Mini-Game (with Demo Attract Mode)
// ============================================================================
const focusDash = (() => {
  const W = 360, H = 150, GY = 122, PX = 56, R = 11, BEST_KEY = 'clarix_focus_dash_best';
  const canvas = dom.focusDashCanvas;
  const ctx = canvas ? canvas.getContext('2d') : null;
  let active = false, rafId = 0, lastTs = 0, mode = 'demo'; // 'demo' | 'play' | 'over'
  let py = GY - R, vy = 0, jumps = 0, speed = 155, score = 0, best = 0;
  let obsTimer = 0.75, sparkTimer = 0.45, gridOff = 0, overAt = 0;
  let blocks = [], sparks = [], pops = [], particles = [];

  try { best = Math.max(0, parseInt(localStorage.getItem(BEST_KEY) || '0', 10) || 0); } catch {}
  const syncHud = () => {
    const s = Math.floor(score);
    if (mode === 'play' && s > best) { best = s; try { localStorage.setItem(BEST_KEY, String(best)); } catch {} }
    if (dom.focusDashScore) dom.focusDashScore.textContent = String(s);
    if (dom.focusDashBest) dom.focusDashBest.textContent = String(best);
  };
  const syncCallout = () => {
    if (!dom.focusDashCallout || !dom.focusDashCalloutText) return;
    if (mode === 'play') {
      dom.focusDashCallout.classList.add('hidden');
      dom.focusDashCallout.classList.remove('is-over');
    } else if (mode === 'over') {
      dom.focusDashCalloutText.textContent = 'Game Over • Tap to Retry';
      dom.focusDashCallout.classList.remove('hidden');
      dom.focusDashCallout.classList.add('is-over');
    } else {
      dom.focusDashCalloutText.textContent = '▶ TAP OR PRESS SPACE TO PLAY';
      dom.focusDashCallout.classList.remove('hidden', 'is-over');
    }
  };
  const emitSparks = (x, y, color, count = 6, spread = 120) => {
    for (let i = 0; i < count; i++) {
      const a = Math.random() * Math.PI * 2, spd = 35 + Math.random() * spread;
      particles.push({ x, y, vx: Math.cos(a) * spd - 24, vy: Math.sin(a) * spd - 20, t: 0, color });
    }
  };
  const reset = (nextMode) => {
    mode = nextMode; py = GY - R; vy = 0; jumps = 0; speed = 155; score = 0;
    obsTimer = 0.72; sparkTimer = 0.42; pops = []; particles = [];
    if (nextMode === 'demo') {
      blocks = [{ x: 245, y: GY - 24, w: 20, h: 24 }];
      sparks = [{ x: 180, y: 78 }, { x: 325, y: 58 }];
    } else {
      blocks = []; sparks = [];
    }
    syncHud(); syncCallout();
  };
  const doJump = (boost = false) => {
    if (jumps < 2) {
      vy = jumps === 0 ? (boost ? -375 : -365) : -315;
      jumps += 1;
      emitSparks(PX - 2, py + R, jumps === 1 ? '#22D3EE' : '#A78BFA', 6, 85);
    }
  };
  const jump = () => {
    if (!active) return;
    if (mode === 'over' && performance.now() - overAt < 180) return;
    if (mode !== 'play') reset('play');
    doJump();
  };
  const onPointer = (e) => { e.preventDefault(); e.stopPropagation(); jump(); };
  const onKey = (e) => {
    if (!active || e.repeat || dom.progressOverlay.classList.contains('hidden')) return;
    if ((e.code === 'Space' || e.key === ' ') && document.activeElement !== dom.cancelProcessBtn) {
      e.preventDefault(); jump();
    }
  };
  if (canvas) {
    canvas.addEventListener('pointerdown', onPointer);
    canvas.addEventListener('dblclick', (e) => e.stopPropagation());
  }

  const drawStar = (x, y, r) => {
    ctx.beginPath();
    for (let i = 0; i < 8; i++) {
      const a = (i * Math.PI) / 4, rad = i % 2 === 0 ? r : r * 0.36;
      ctx[i ? 'lineTo' : 'moveTo'](x + Math.cos(a) * rad, y + Math.sin(a) * rad);
    }
    ctx.closePath(); ctx.fill();
  };

  const frame = (ts) => {
    if (!active || !ctx) return;
    const dt = Math.min(0.05, Math.max(0, (ts - lastTs) / 1000));
    lastTs = ts;
    const runningWorld = mode === 'play' || mode === 'demo';
    gridOff = (gridOff + (runningWorld ? speed : 28) * dt) % 28;

    if (runningWorld) {
      if (mode === 'play') {
        score += dt * 12;
        speed = Math.min(270, speed + dt * 4.5);
      } else {
        speed = 152;
        const incoming = blocks.find((b) => b.x > PX + 4 && b.x < PX + 76);
        const hiSpark = sparks.find((s) => s.x > PX - 8 && s.x < PX + 36 && s.y < py - 18);
        if (jumps === 0 && (incoming || hiSpark)) doJump(Boolean(incoming));
      }

      vy += 1260 * dt; py += vy * dt;
      if (py < R + 4) { py = R + 4; vy = Math.max(0, vy); }
      if (py >= GY - R) { py = GY - R; vy = 0; jumps = 0; }

      if ((obsTimer -= dt) <= 0) {
        const w = 17 + Math.random() * 13, h = 19 + Math.random() * 20;
        blocks.push({ x: W + 18, y: GY - h, w, h });
        obsTimer = Math.max(0.7, 1.38 - (speed - 155) * 0.004) + Math.random() * 0.45;
      }
      if ((sparkTimer -= dt) <= 0) {
        sparks.push({ x: W + 14, y: 38 + Math.random() * 64 });
        sparkTimer = 0.72 + Math.random() * 0.72;
      }

      for (let i = blocks.length - 1; i >= 0; i--) {
        const b = blocks[i]; b.x -= speed * dt;
        if (b.x + b.w < -14) { blocks.splice(i, 1); continue; }
        if (mode === 'play' && PX + R - 3 > b.x && PX - R + 3 < b.x + b.w && py + R - 3 > b.y && py - R + 3 < b.y + b.h) {
          mode = 'over'; overAt = performance.now();
          emitSparks(PX, py, '#FB7185', 12, 150);
          syncCallout();
        }
      }
      for (let i = sparks.length - 1; i >= 0; i--) {
        const s = sparks[i]; s.x -= speed * 0.94 * dt;
        if (s.x < -14) { sparks.splice(i, 1); continue; }
        if (Math.hypot(PX - s.x, py - s.y) < R + 10) {
          if (mode === 'play') score += 10;
          pops.push({ x: s.x, y: s.y, t: 0 });
          emitSparks(s.x, s.y, '#67E8F9', 8, 115);
          sparks.splice(i, 1);
        }
      }
      if (mode === 'play') syncHud();
    }

    ctx.clearRect(0, 0, W, H);
    ctx.strokeStyle = 'rgba(129, 140, 248, 0.16)'; ctx.lineWidth = 1;
    for (let x = -gridOff; x < W; x += 28) { ctx.beginPath(); ctx.moveTo(x, GY); ctx.lineTo(x - 14, H); ctx.stroke(); }
    const gLine = ctx.createLinearGradient(0, 0, W, 0);
    gLine.addColorStop(0, 'rgba(99, 102, 241, 0.32)'); gLine.addColorStop(0.5, 'rgba(34, 211, 238, 0.9)'); gLine.addColorStop(1, 'rgba(168, 85, 247, 0.35)');
    ctx.strokeStyle = gLine; ctx.lineWidth = 2; ctx.beginPath(); ctx.moveTo(0, GY); ctx.lineTo(W, GY); ctx.stroke();

    // Blurry obstacle blocks (layered out-of-focus purple/magenta glow)
    for (const b of blocks) {
      ctx.fillStyle = 'rgba(168, 85, 247, 0.2)'; ctx.fillRect(b.x - 4, b.y - 4, b.w + 8, b.h + 8);
      ctx.fillStyle = 'rgba(192, 132, 252, 0.36)'; ctx.fillRect(b.x - 1.5, b.y - 1.5, b.w + 3, b.h + 3);
      ctx.fillStyle = 'rgba(139, 92, 246, 0.82)'; ctx.fillRect(b.x + 1, b.y + 1, b.w - 2, b.h - 2);
    }

    // Sharp star sparks & collect pop rings
    ctx.fillStyle = '#E0F2FE'; ctx.shadowColor = '#22D3EE'; ctx.shadowBlur = 12;
    for (const s of sparks) drawStar(s.x, s.y, 8);
    ctx.shadowBlur = 0;
    for (let i = pops.length - 1; i >= 0; i--) {
      const p = pops[i]; p.t += dt * 3.2;
      if (p.t >= 1) { pops.splice(i, 1); continue; }
      ctx.strokeStyle = `rgba(34, 211, 238, ${1 - p.t})`; ctx.lineWidth = 1.8;
      ctx.beginPath(); ctx.arc(p.x, p.y, 6 + p.t * 16, 0, Math.PI * 2); ctx.stroke();
    }

    // Crisp particle sparks
    for (let i = particles.length - 1; i >= 0; i--) {
      const p = particles[i]; p.t += dt * 2.6; p.x += p.vx * dt; p.y += p.vy * dt; p.vy += 320 * dt;
      if (p.t >= 1) { particles.splice(i, 1); continue; }
      ctx.globalAlpha = 1 - p.t; ctx.fillStyle = p.color;
      ctx.fillRect(p.x - 1.5, p.y - 1.5, 3, 3);
    }
    ctx.globalAlpha = 1;

    // Glowing cyan Clarix lens
    ctx.save(); ctx.shadowColor = '#22D3EE'; ctx.shadowBlur = 16;
    ctx.fillStyle = 'rgba(34, 211, 238, 0.28)'; ctx.beginPath(); ctx.arc(PX, py, R + 2.5, 0, Math.PI * 2); ctx.fill();
    ctx.strokeStyle = '#22D3EE'; ctx.lineWidth = 2.4; ctx.beginPath(); ctx.arc(PX, py, R - 1, 0, Math.PI * 2); ctx.stroke();
    ctx.fillStyle = '#E0F2FE'; ctx.beginPath(); ctx.arc(PX - 2.6, py - 2.6, 2.5, 0, Math.PI * 2); ctx.fill();
    ctx.restore();

    rafId = requestAnimationFrame(frame);
  };

  return {
    start() {
      if (!canvas || !ctx || active) return;
      const dpr = Math.min(window.devicePixelRatio || 1, 2);
      canvas.width = W * dpr; canvas.height = H * dpr; ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
      active = true; reset('demo'); lastTs = performance.now();
      window.addEventListener('keydown', onKey);
      rafId = requestAnimationFrame(frame);
    },
    stop() {
      if (!active && !rafId) return;
      active = false;
      if (rafId) { cancelAnimationFrame(rafId); rafId = 0; }
      window.removeEventListener('keydown', onKey);
    }
  };
})();

async function runEnhancement() {
  if (!state.originalCanvas || state.isProcessing) return;

  state.isProcessing = true;
  state.abortController = new AbortController();
  const signal = state.abortController.signal;

  dom.enhanceBtn.disabled = true;
  dom.changePhotoBtn.disabled = true;
  dom.progressOverlay.classList.remove('hidden');
  focusDash.start();
  dom.safetyNotice.classList.add('hidden');

  updateProgressUI({
    percent: 4,
    title: 'Preparing AI Studio...',
    subtitle: 'Enhancing your photo privately on-device',
    extra: '100% Private'
  });

  const t0 = performance.now();

  try {
    let resultCanvas = null;
    let safetyInfo = null;
    let faceRestored = false;
    let wasBrightened = false;
    const enhanceFaces = Boolean(dom.smartFaceToggle?.checked);
    const skinBrighten = dom.skinBrightenToggle ? Boolean(dom.skinBrightenToggle.checked) : true;

    // Hybrid routing: use full-precision Python AI server when configured & healthy,
    // otherwise fall back seamlessly to the local browser engine.
    const serverModeMap = { smart: 'smart_hd', upscale: 'ultra_4x', color: 'color_fix' };
    const serverInputCanvas =
      state.mode === 'color' && state.hasEnhanced && state.rawEnhancedCanvas
        ? state.rawEnhancedCanvas
        : state.originalCanvas;

    const serverHealth = await engine.checkServerHealth();
    if (serverHealth.available) {
      try {
        const srvRes = await engine.enhanceViaServer(serverInputCanvas, {
          mode: serverModeMap[state.mode] || 'smart_hd',
          scale: state.scale,
          preset: state.colorPreset,
          enhanceFaces,
          skinBrighten,
          strength: 1.0,
          signal,
          onProgress: updateProgressUI
        });
        resultCanvas = srvRes.canvas;
        safetyInfo = srvRes.safetyInfo;
        faceRestored = Boolean(srvRes.faceRestored);
        wasBrightened = Boolean(srvRes.wasBrightened);
      } catch (srvErr) {
        if (srvErr?.name === 'AbortError') throw srvErr;
        console.warn('[Clarix] Server unreachable, falling back to on-device browser engine:', srvErr);
      }
    }

    if (!resultCanvas) {
      if (state.mode === 'color') {
        updateProgressUI({
          percent: 45,
          title: 'Sharpening & Enhancing Details...',
          subtitle: 'Balancing brightness, contrast, and natural colors',
          extra: 'Instant Fix'
        });
        await new Promise((r) => requestAnimationFrame(r));

        // Apply Color & Light Fix on top of existing HD canvas if already upscaled, else original
        const inputCanvas = state.hasEnhanced && state.rawEnhancedCanvas
          ? state.rawEnhancedCanvas
          : state.originalCanvas;
        const res = runInstantColorEnhance(inputCanvas, state.colorPreset);
        resultCanvas = res.canvas;
        updateProgressUI({
          percent: 100,
          title: 'Finalizing HD Photo...',
          subtitle: 'Natural color & light balance ready',
          extra: 'Complete'
        });
      } else if (state.mode === 'smart') {
        const res = await engine.runSmartEnhance(state.originalCanvas, {
          enhanceFaces,
          skinBrighten,
          signal,
          onProgress: updateProgressUI
        });
        resultCanvas = res.canvas;
        safetyInfo = res.safetyInfo;
        faceRestored = Boolean(res.faceRestored);
        wasBrightened = Boolean(res.wasBrightened);
      } else if (state.mode === 'upscale') {
        const res = await engine.runUpscale(state.originalCanvas, {
          targetScale: state.scale,
          signal,
          onProgress: updateProgressUI
        });
        resultCanvas = res.canvas;
        safetyInfo = res.safetyInfo;
      }
    }

    if (!resultCanvas) return;

    const elapsedSec = ((performance.now() - t0) / 1000).toFixed(1);

    // Replace previous enhanced buffer cleanly
    disposeOffscreen(state.rawEnhancedCanvas);
    state.rawEnhancedCanvas = resultCanvas;
    state.hasEnhanced = true;

    // Apply full 100% enhancement strength by default (face already uses natural 85% seamless blend)
    setStrength(100);

    // Friendly notice if a very large photo was auto-resized for smooth on-device speed
    if (safetyInfo && safetyInfo.wasDownscaled) {
      dom.safetyNoticeText.textContent =
        `Large photo optimized from ${safetyInfo.originalWidth}×${safetyInfo.originalHeight} to ${safetyInfo.safeWidth}×${safetyInfo.safeHeight} before HD enhancement for fast, smooth processing.`;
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

    // Update UI metadata & prominently highlight Export/Share
    const origW = state.originalCanvas.width;
    const origH = state.originalCanvas.height;
    dom.resolutionLabel.textContent = `${origW}×${origH} → ${resultCanvas.width}×${resultCanvas.height}`;
    dom.beforeDimBadge.textContent = `${origW}×${origH}`;
    dom.afterDimBadge.textContent = `${resultCanvas.width}×${resultCanvas.height}`;
    dom.afterLabelText.textContent = 'After HD';

    dom.exportDimTag.textContent = `${resultCanvas.width} × ${resultCanvas.height}px Ready`;
    dom.exportDimTag.className = 'card-tag ready';
    dom.exportCard.classList.add('is-ready');
    dom.downloadBtn.classList.add('is-ready-highlight');

    const modeBadge = faceRestored
      ? (wasBrightened ? 'HD + Portrait & Light Boost' : 'HD + Portrait Restored')
      : state.mode === 'color'
        ? 'Color & Light Fixed'
        : (wasBrightened ? 'HD Clarity & Light Boost' : 'HD Clarity');
    dom.timingText.textContent = `${modeBadge} in ${elapsedSec}s`;
    dom.timingBadge.classList.remove('hidden');

    dom.downloadBtn.disabled = false;
    dom.shareBtn.disabled = false;
    dom.holdOriginalBtn.disabled = false;
    updateEnhanceButtonLabel();

    setSplitPercent(state.splitPercent);
    await refreshCacheStatus();
    showToast(`HD photo ready (${resultCanvas.width}×${resultCanvas.height}) — drag the slider to compare!`, 'success');
  } catch (err) {
    if (err?.name === 'AbortError') {
      dom.afterDimBadge.textContent = 'Paused';
      dom.exportDimTag.textContent = 'Ready to enhance';
      showToast('Enhancement cancelled.', 'info');
    } else {
      console.error('[Clarix] Enhancement error:', err);
      dom.afterDimBadge.textContent = 'Try again';
      dom.exportDimTag.textContent = 'Ready to enhance';
      showToast(err?.message || 'Unable to enhance this photo right now. Try Color & Light Fix or another image.', 'error', 5000);
    }
  } finally {
    focusDash.stop();
    state.isProcessing = false;
    state.abortController = null;
    dom.enhanceBtn.disabled = false;
    dom.changePhotoBtn.disabled = false;
    dom.progressOverlay.classList.add('hidden');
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

  dom.labelBefore.style.opacity = state.splitPercent < 14 ? '0.2' : '1';
  dom.labelAfter.style.opacity = state.splitPercent > 86 ? '0.2' : '1';
}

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

  const activePointers = new Map();
  let pinchStartDist = 0;
  let pinchStartZoom = 1;

  const updateSplitFromClientX = (clientX) => {
    const rect = dom.compareViewport.getBoundingClientRect();
    if (rect.width <= 0) return;
    const pct = ((clientX - rect.left) / rect.width) * 100;
    setSplitPercent(pct);
  };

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

  dom.compareViewport.addEventListener('wheel', (e) => {
    if (!state.originalCanvas) return;
    e.preventDefault();
    const factor = e.deltaY < 0 ? 1.18 : 0.85;
    setZoom(state.zoom * factor);
  }, { passive: false });

  dom.compareViewport.addEventListener('dblclick', (e) => {
    if (e.target === dom.sliderDivider || dom.progressOverlay.contains(e.target)) return;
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

    if (navigator.clipboard && typeof window.ClipboardItem === 'function') {
      const pngBlob = mime === 'image/png'
        ? blob
        : await new Promise((res) => dom.afterCanvas.toBlob(res, 'image/png'));
      await navigator.clipboard.write([new window.ClipboardItem({ 'image/png': pngBlob })]);
      showToast('HD photo copied to clipboard!', 'success');
      return;
    }

    await handleDownload();
  } catch (err) {
    if (err?.name !== 'AbortError') {
      console.error(err);
      showToast('Share unavailable in this browser — use Download HD instead.', 'info');
    }
  }
}

// ============================================================================
// Event Binding
// ============================================================================
function bindEvents() {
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

  window.addEventListener('paste', (e) => {
    const item = Array.from(e.clipboardData?.items || []).find((i) => i.type.startsWith('image/'));
    if (item) {
      const file = item.getAsFile();
      if (file) handleFileSelection(file);
    }
  });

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

  // Scale Toggle (2x / 4x in Ultra 4x mode)
  dom.scaleButtons.forEach((btn) => {
    btn.addEventListener('click', () => {
      if (state.isProcessing) return;
      state.scale = Number(btn.dataset.scale);
      dom.scaleButtons.forEach((b) => b.classList.toggle('active', b === btn));
      updateEnhanceButtonLabel();
    });
  });

  // Instant Color & Light Fix presets
  dom.presetChips.forEach((chip) => {
    chip.addEventListener('click', () => {
      if (state.isProcessing) return;
      state.colorPreset = chip.dataset.preset;
      dom.presetChips.forEach((c) => c.classList.toggle('active', c === chip));
      updateEnhanceButtonLabel();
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

  // Re-run / Apply & Cancel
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

  // Reset local saved studio data
  dom.clearCacheBtn.addEventListener('click', async () => {
    await clearModelCache();
    engine.clearSessions();
    await refreshCacheStatus();
    showToast('On-device AI Studio data cleared.', 'info');
  });

  setupComparisonInteractions();
}

boot();
