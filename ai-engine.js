/**
 * Clarix AI Engine — Main-Thread Orchestrator for Dedicated ONNX Web Worker (`ai-worker.js`)
 * Keeps the browser UI thread 100% responsive (60fps animations & instant Cancel) by running
 * ONNX Runtime Web session compilation, tiled Real-ESRGAN, and GFPGAN v1.4 inside `ai-worker.js`
 * using zero-copy Transferable ArrayBuffers.
 */

import { applySmartFrameClarityAndTone } from './filters.js';

const MODEL_CACHE_NAME = 'clarix-onnx-models-v1';

export const MODEL_REGISTRY = {
  upscale: {
    id: 'realesr-general-x4v3',
    label: 'Real-ESRGAN General x4v3',
    approxMB: 4.6,
    scale: 4,
    cacheKey: 'https://clarix.local/models/realesr-general-x4v3.onnx'
  },
  face: {
    id: 'gfpgan-v1.4',
    label: 'GFPGAN v1.4 (Face Restore)',
    approxMB: 162.4,
    inputSize: 512,
    cacheKey: 'https://clarix.local/models/gfpgan_1.4_w16.onnx'
  }
};

export function isMobileOrLowMemory() {
  const smallScreen = typeof window !== 'undefined' && window.innerWidth < 768;
  const lowMem = typeof navigator !== 'undefined' && navigator.deviceMemory && navigator.deviceMemory <= 4;
  return Boolean(smallScreen || lowMem);
}

/**
 * Detect whether WebGPU is truly usable (not just present on navigator).
 */
export async function detectRuntimeCapabilities() {
  let hasWebGPU = false;
  let gpuName = '';

  if (typeof navigator !== 'undefined' && 'gpu' in navigator && navigator.gpu) {
    try {
      const adapter = await navigator.gpu.requestAdapter();
      if (adapter) {
        hasWebGPU = true;
        if (adapter.info && (adapter.info.description || adapter.info.vendor)) {
          gpuName = adapter.info.description || adapter.info.vendor;
        }
      }
    } catch {
      hasWebGPU = false;
    }
  }

  const hasWebGL = (() => {
    try {
      const c = document.createElement('canvas');
      return Boolean(c.getContext('webgl2') || c.getContext('webgl'));
    } catch {
      return false;
    }
  })();

  return {
    webgpu: hasWebGPU,
    wasm: typeof WebAssembly === 'object',
    webgl: hasWebGL,
    worker: typeof Worker === 'function',
    gpuName,
    mobile: isMobileOrLowMemory()
  };
}

export async function getModelCacheSummary() {
  if (!('caches' in window)) return { count: 0, totalMB: 0, names: [] };
  try {
    const cache = await caches.open(MODEL_CACHE_NAME);
    const keys = await cache.keys();
    let totalBytes = 0;
    const names = [];
    for (const req of keys) {
      const res = await cache.match(req);
      if (res) {
        const len = Number(res.headers.get('Content-Length') || 0);
        totalBytes += len;
        if (req.url.includes('realesr')) names.push('Real-ESRGAN');
        else if (req.url.includes('gfpgan')) names.push('GFPGAN');
      }
    }
    return {
      count: keys.length,
      totalMB: totalBytes / (1024 * 1024),
      names
    };
  } catch {
    return { count: 0, totalMB: 0, names: [] };
  }
}

export async function clearModelCache() {
  if ('caches' in window) {
    await caches.delete(MODEL_CACHE_NAME);
  }
}

/**
 * Memory & Mobile Safety Guard:
 * Downscales oversized inputs while preserving aspect ratio before neural inference.
 */
export function prepareSafeInputCanvas(sourceCanvas, maxSideOverride = null) {
  const mobile = isMobileOrLowMemory();
  const maxSide = maxSideOverride || (mobile ? 768 : 1024);
  const origW = sourceCanvas.width;
  const origH = sourceCanvas.height;
  const longest = Math.max(origW, origH);

  if (longest <= maxSide) {
    return {
      canvas: sourceCanvas,
      ownsCanvas: false,
      wasDownscaled: false,
      originalWidth: origW,
      originalHeight: origH,
      safeWidth: origW,
      safeHeight: origH
    };
  }

  const ratio = maxSide / longest;
  const safeW = Math.max(16, Math.round(origW * ratio));
  const safeH = Math.max(16, Math.round(origH * ratio));

  const safeCanvas = document.createElement('canvas');
  safeCanvas.width = safeW;
  safeCanvas.height = safeH;
  const ctx = safeCanvas.getContext('2d', { willReadFrequently: true });
  ctx.imageSmoothingEnabled = true;
  ctx.imageSmoothingQuality = 'high';
  ctx.drawImage(sourceCanvas, 0, 0, safeW, safeH);

  return {
    canvas: safeCanvas,
    ownsCanvas: true,
    wasDownscaled: true,
    originalWidth: origW,
    originalHeight: origH,
    safeWidth: safeW,
    safeHeight: safeH
  };
}

function disposeCanvas(canvas) {
  if (!canvas) return;
  canvas.width = 0;
  canvas.height = 0;
}

/**
 * Extract an exact square crop centered on `box`, edge-padding cleanly if the box
 * extends slightly past canvas borders (keeps face centered inside GFPGAN's 512x512 frame).
 */
function drawCenteredSquareCrop(srcCanvas, box, targetCtx, targetSize = 512) {
  const w = srcCanvas.width;
  const h = srcCanvas.height;
  const size = Math.max(32, Math.round(box.size));
  const sx = Math.round(box.x);
  const sy = Math.round(box.y);

  if (sx >= 0 && sy >= 0 && sx + size <= w && sy + size <= h) {
    targetCtx.clearRect(0, 0, targetSize, targetSize);
    targetCtx.imageSmoothingEnabled = true;
    targetCtx.imageSmoothingQuality = 'high';
    targetCtx.drawImage(srcCanvas, sx, sy, size, size, 0, 0, targetSize, targetSize);
    return;
  }

  const padCanvas = document.createElement('canvas');
  padCanvas.width = size;
  padCanvas.height = size;
  const pctx = padCanvas.getContext('2d');

  const intersectX = Math.max(0, sx);
  const intersectY = Math.max(0, sy);
  const intersectR = Math.min(w, sx + size);
  const intersectB = Math.min(h, sy + size);
  const copyW = Math.max(0, intersectR - intersectX);
  const copyH = Math.max(0, intersectB - intersectY);
  const dstX = intersectX - sx;
  const dstY = intersectY - sy;

  if (copyW > 0 && copyH > 0) {
    pctx.drawImage(srcCanvas, intersectX, intersectY, copyW, copyH, 0, 0, size, size);
    pctx.drawImage(srcCanvas, intersectX, intersectY, copyW, copyH, dstX, dstY, copyW, copyH);
  }

  targetCtx.clearRect(0, 0, targetSize, targetSize);
  targetCtx.imageSmoothingEnabled = true;
  targetCtx.imageSmoothingQuality = 'high';
  targetCtx.drawImage(padCanvas, 0, 0, size, size, 0, 0, targetSize, targetSize);
  disposeCanvas(padCanvas);
}

/**
 * Estimate tight square head bounding box for portrait face restoration (~25% forehead/chin margin):
 * 1) Uses native browser FaceDetector API when available
 * 2) Falls back to a multi-scale sliding-window skin + facial-contrast head detector
 * When `requireHighConfidence` is true (used by Smart HD Auto mode), returns [] on non-portrait scenes
 * so landscapes/cityscapes skip face processing and finish rapidly.
 */
async function detectPortraitFaceBoxes(canvas, { requireHighConfidence = false } = {}) {
  const w = canvas.width;
  const h = canvas.height;
  const minDim = Math.min(w, h);

  if (typeof window.FaceDetector === 'function') {
    try {
      const detector = new window.FaceDetector({ fastMode: true, maxDetectedFaces: 3 });
      const faces = await detector.detect(canvas);
      if (faces && faces.length > 0) {
        return faces.map((f) => {
          const b = f.boundingBox;
          const size = Math.round(Math.max(b.width, b.height) * 1.28);
          const cx = b.x + b.width * 0.5;
          const cy = b.y + b.height * 0.46;
          return {
            x: Math.round(cx - size * 0.5),
            y: Math.round(cy - size * 0.5),
            size,
            detectedByApi: true
          };
        });
      }
      if (requireHighConfidence) {
        // Native FaceDetector confirmed zero faces in the photo
        return [];
      }
    } catch {
      // Fallback below
    }
  }

  const sampleSize = 128;
  const scale = sampleSize / Math.max(w, h);
  const sw = Math.max(24, Math.round(w * scale));
  const sh = Math.max(24, Math.round(h * scale));
  const tmp = document.createElement('canvas');
  tmp.width = sw;
  tmp.height = sh;
  const tctx = tmp.getContext('2d', { willReadFrequently: true });
  tctx.drawImage(canvas, 0, 0, sw, sh);
  const pixels = tctx.getImageData(0, 0, sw, sh).data;
  disposeCanvas(tmp);

  const stride = sw + 1;
  const skinInt = new Float32Array((sw + 1) * (sh + 1));
  const edgeInt = new Float32Array((sw + 1) * (sh + 1));

  for (let y = 0; y < sh; y++) {
    let rowSkin = 0;
    let rowEdge = 0;
    for (let x = 0; x < sw; x++) {
      const idx = (y * sw + x) * 4;
      const r = pixels[idx];
      const g = pixels[idx + 1];
      const b = pixels[idx + 2];

      const lum = 0.299 * r + 0.587 * g + 0.114 * b;
      const cb = 128 - 0.168736 * r - 0.331264 * g + 0.5 * b;
      const cr = 128 + 0.5 * r - 0.418688 * g - 0.081312 * b;

      const isSkin =
        cb >= 75 && cb <= 128 &&
        cr >= 132 && cr <= 176 &&
        r > 42 && g > 24 && b > 16 &&
        r >= g * 0.92 && (r - b) > 10 &&
        lum > 35 && lum < 245
          ? 1.0
          : 0.0;

      let grad = 0;
      if (x > 0 && y > 0) {
        const idxL = (y * sw + (x - 1)) * 4;
        const idxT = ((y - 1) * sw + x) * 4;
        const lumL = 0.299 * pixels[idxL] + 0.587 * pixels[idxL + 1] + 0.114 * pixels[idxL + 2];
        const lumT = 0.299 * pixels[idxT] + 0.587 * pixels[idxT + 1] + 0.114 * pixels[idxT + 2];
        grad = Math.min(1.0, (Math.abs(lum - lumL) + Math.abs(lum - lumT)) / 65.0);
      }

      rowSkin += isSkin;
      rowEdge += grad;
      const pos = (y + 1) * stride + (x + 1);
      skinInt[pos] = skinInt[y * stride + (x + 1)] + rowSkin;
      edgeInt[pos] = edgeInt[y * stride + (x + 1)] + rowEdge;
    }
  }

  const rectMean = (intImg, x0, y0, x1, y1) => {
    const cx0 = Math.max(0, Math.min(sw, Math.round(x0)));
    const cy0 = Math.max(0, Math.min(sh, Math.round(y0)));
    const cx1 = Math.max(cx0 + 1, Math.min(sw, Math.round(x1)));
    const cy1 = Math.max(cy0 + 1, Math.min(sh, Math.round(y1)));
    const area = (cx1 - cx0) * (cy1 - cy0);
    const sum =
      intImg[cy1 * stride + cx1] -
      intImg[cy0 * stride + cx1] -
      intImg[cy1 * stride + cx0] +
      intImg[cy0 * stride + cx0];
    return sum / area;
  };

  const minSampleDim = Math.min(sw, sh);
  const candidateFracs = [0.24, 0.30, 0.36, 0.44, 0.52, 0.60];
  let bestScore = -1;
  let bestBox = null;

  for (const frac of candidateFracs) {
    const boxS = Math.max(14, Math.round(minSampleDim * frac));
    const step = Math.max(2, Math.round(boxS * 0.12));
    const maxY = Math.max(0, Math.min(sh - boxS, Math.round(sh * 0.72 - boxS * 0.5)));

    for (let y = 0; y <= maxY; y += step) {
      for (let x = 0; x <= sw - boxS; x += step) {
        const coreSkin = rectMean(
          skinInt,
          x + boxS * 0.18,
          y + boxS * 0.18,
          x + boxS * 0.82,
          y + boxS * 0.82
        );
        if (coreSkin < 0.22) continue;

        const faceDetail = rectMean(
          edgeInt,
          x + boxS * 0.16,
          y + boxS * 0.24,
          x + boxS * 0.84,
          y + boxS * 0.78
        );

        const outerPad = boxS * 0.28;
        const leftSkin = x > 2 ? rectMean(skinInt, x - outerPad, y + boxS * 0.15, x, y + boxS * 0.85) : 0;
        const rightSkin = x + boxS < sw - 2 ? rectMean(skinInt, x + boxS, y + boxS * 0.15, x + boxS + outerPad, y + boxS * 0.85) : 0;
        const surroundSkin = 0.5 * (leftSkin + rightSkin);

        const cxNorm = (x + boxS * 0.5) / sw;
        const cyNorm = (y + boxS * 0.5) / sh;
        const centerPrior = 1.0 - Math.abs(cxNorm - 0.5) * 0.35;
        const upperPrior = 1.0 - Math.abs(cyNorm - 0.34) * 0.45;

        const score =
          (coreSkin * 1.15 - surroundSkin * 0.55) *
          (0.45 + faceDetail * 1.2) *
          Math.max(0.4, centerPrior * upperPrior);

        if (score > bestScore) {
          bestScore = score;
          bestBox = { x, y, size: boxS };
        }
      }
    }
  }

  const minScoreThreshold = requireHighConfidence ? 0.24 : 0.16;
  if (bestBox && bestScore > minScoreThreshold) {
    const rawSize = (bestBox.size / scale) * 1.26;
    const size = Math.round(Math.max(minDim * 0.26, Math.min(minDim * 0.70, rawSize)));
    const cx = (bestBox.x + bestBox.size * 0.5) / scale;
    const cy = (bestBox.y + bestBox.size * 0.47) / scale;
    return [{
      x: Math.round(cx - size * 0.5),
      y: Math.round(cy - size * 0.5),
      size,
      detectedByApi: false
    }];
  }

  if (requireHighConfidence) {
    return [];
  }

  const fallbackSize = Math.round(minDim * 0.58);
  return [{
    x: Math.round((w - fallbackSize) * 0.5),
    y: Math.round(Math.max(0, h * 0.08)),
    size: fallbackSize,
    detectedByApi: false
  }];
}

/**
 * Main ONNX AI Engine — delegates heavy compute to a dedicated Web Worker (`./ai-worker.js`).
 */
export class ClarixAIEngine {
  constructor() {
    this.worker = null;
    this.pendingJobs = new Map();
    this.nextJobId = 1;
    this.activeProvider = 'wasm';
    this.capabilities = null;
    // Retained for backward compatibility with callers inspecting sessions
    this.sessions = {
      clear: () => this.clearSessions()
    };
  }

  async init() {
    this.capabilities = await detectRuntimeCapabilities();
    this.activeProvider = this.capabilities.webgpu ? 'webgpu' : 'wasm';
    return this.capabilities;
  }

  ensureWorker() {
    if (this.worker) return this.worker;

    const worker = new Worker('./ai-worker.js');
    worker.onmessage = (event) => {
      const msg = event.data;
      if (!msg || !msg.jobId) return;
      const job = this.pendingJobs.get(msg.jobId);
      if (!job) return;

      if (msg.type === 'progress') {
        job.stage = msg.stage || job.stage;
        job.onProgress?.(msg);
      } else if (msg.type === 'result') {
        this.pendingJobs.delete(msg.jobId);
        job.cleanup?.();
        job.resolve(msg);
      } else if (msg.type === 'error') {
        this.pendingJobs.delete(msg.jobId);
        job.cleanup?.();
        const err = msg.name === 'AbortError'
          ? new DOMException('Cancelled', 'AbortError')
          : new Error(msg.message || 'ONNX worker failed.');
        job.reject(err);
      }
    };

    worker.onerror = (errEvent) => {
      const err = new Error(errEvent?.message || 'AI Worker crashed unexpectedly.');
      this.rejectAllAndReset(err);
    };

    this.worker = worker;
    return worker;
  }

  rejectAllAndReset(err) {
    for (const job of this.pendingJobs.values()) {
      job.cleanup?.();
      job.reject(err);
    }
    this.pendingJobs.clear();
    if (this.worker) {
      try { this.worker.terminate(); } catch {}
      this.worker = null;
    }
  }

  clearSessions() {
    if (this.worker) {
      try {
        this.worker.postMessage({ type: 'clearSessions' });
      } catch {}
    }
  }

  runWorkerTask(payload, transferables, { onProgress, signal } = {}) {
    const worker = this.ensureWorker();
    const jobId = this.nextJobId++;

    return new Promise((resolve, reject) => {
      if (signal?.aborted) {
        reject(new DOMException('Cancelled', 'AbortError'));
        return;
      }

      const onAbort = () => {
        const job = this.pendingJobs.get(jobId);
        if (!job) return;
        this.pendingJobs.delete(jobId);
        job.cleanup?.();

        // During model download, abort fetch gracefully so worker stays warm.
        // During WASM init/inference, terminate worker immediately for instant responsive Cancel!
        if (job.stage === 'download') {
          try { worker.postMessage({ type: 'cancel', jobId }); } catch {}
        } else {
          try { worker.terminate(); } catch {}
          if (this.worker === worker) this.worker = null;
        }
        reject(new DOMException('Cancelled', 'AbortError'));
      };

      const cleanup = () => {
        if (signal) signal.removeEventListener('abort', onAbort);
      };

      if (signal) {
        signal.addEventListener('abort', onAbort, { once: true });
      }

      this.pendingJobs.set(jobId, {
        resolve,
        reject,
        onProgress,
        cleanup,
        stage: 'download'
      });

      worker.postMessage({ ...payload, jobId }, transferables);
    });
  }

  /**
   * Mode 2: Ultra 4x / 2x Upscale via zero-copy Web Worker.
   */
  async runUpscale(
    sourceCanvas,
    { targetScale = 4, onProgress, signal, progressScale = 1.0, maxSideOverride = null, tileSizeOverride = null } = {}
  ) {
    const mobile = isMobileOrLowMemory();
    const safe = prepareSafeInputCanvas(sourceCanvas, maxSideOverride || (mobile ? 768 : 1024));

    try {
      const inW = safe.safeWidth;
      const inH = safe.safeHeight;
      const srcCtx = safe.canvas.getContext('2d', { willReadFrequently: true });
      const srcImgData = srcCtx.getImageData(0, 0, inW, inH);
      const rgbaCopy = new Uint8ClampedArray(srcImgData.data);

      const res = await this.runWorkerTask(
        {
          type: 'upscale',
          width: inW,
          height: inH,
          targetScale,
          mobile,
          progressScale,
          tileSizeOverride,
          rgbaBuffer: rgbaCopy.buffer
        },
        [rgbaCopy.buffer],
        { onProgress, signal }
      );

      this.activeProvider = res.provider || 'wasm';

      const fullCanvas = document.createElement('canvas');
      fullCanvas.width = res.width;
      fullCanvas.height = res.height;
      const fullCtx = fullCanvas.getContext('2d');
      const outImgData = new ImageData(new Uint8ClampedArray(res.rgbaBuffer), res.width, res.height);
      fullCtx.putImageData(outImgData, 0, 0);

      let resultCanvas = fullCanvas;
      if (targetScale === 2) {
        const halfW = inW * 2;
        const halfH = inH * 2;
        const supersampled = document.createElement('canvas');
        supersampled.width = halfW;
        supersampled.height = halfH;
        const sctx = supersampled.getContext('2d');
        sctx.imageSmoothingEnabled = true;
        sctx.imageSmoothingQuality = 'high';
        sctx.drawImage(fullCanvas, 0, 0, halfW, halfH);
        disposeCanvas(fullCanvas);
        resultCanvas = supersampled;
      }

      if (progressScale >= 1.0) {
        onProgress?.({
          stage: 'done',
          percent: 100,
          title: 'Finalizing HD Photo...',
          subtitle: `${resultCanvas.width}×${resultCanvas.height}px ready`,
          extra: 'Complete'
        });
      }

      return {
        canvas: resultCanvas,
        provider: this.activeProvider,
        safetyInfo: safe
      };
    } finally {
      if (safe.ownsCanvas) {
        disposeCanvas(safe.canvas);
      }
    }
  }

  /**
   * Default Auto Mode: Smart HD & Face Restore (Fast ~8-15s on CPU).
   * 1) Caps internal super-resolution input to max 512px (single 512px tile desktop / 384px mobile)
   *    and produces full crisp HD output directly (never wastes time doing 4x then shrinking to 2x).
   * 2) Automatically restores portrait face(s) when confidently detected.
   * 3) Applies full-frame multi-scale Sobel edge-aware clarity & micro-contrast across clothing,
   *    ties, hair & mid-ground objects (protecting smooth backgrounds & restored faces), plus
   *    automatic low-light / dark selfie tone recovery when luminance < 0.42.
   */
  async runSmartEnhance(sourceCanvas, { enhanceFaces = true, onProgress, signal } = {}) {
    const mobile = isMobileOrLowMemory();
    const smartMaxInput = 512;
    const safe = prepareSafeInputCanvas(sourceCanvas, smartMaxInput);

    try {
      // Detect if the photo contains a portrait face before choosing single-pass vs dual-pass progress
      const detectedBoxes = enhanceFaces
        ? await detectPortraitFaceBoxes(safe.canvas, { requireHighConfidence: true })
        : [];
      const shouldRestoreFace = enhanceFaces && detectedBoxes.length > 0;

      // Step 1: Fast single-pass HD super-resolution (512px max input -> up to 2048px crisp HD directly!)
      const hdRes = await this.runUpscale(safe.canvas, {
        targetScale: 4,
        maxSideOverride: smartMaxInput,
        tileSizeOverride: mobile ? 384 : 512,
        signal,
        progressScale: shouldRestoreFace ? 0.50 : 0.90,
        onProgress
      });

      const baseCanvas = hdRes.canvas;
      let restoredFaceBoxes = [];

      if (shouldRestoreFace) {
        if (signal?.aborted) {
          disposeCanvas(baseCanvas);
          throw new DOMException('Cancelled', 'AbortError');
        }

        // Step 2: Scale detected face box(es) cleanly to the HD canvas & restore facial clarity
        const scaleX = baseCanvas.width / safe.safeWidth;
        const scaleY = baseCanvas.height / safe.safeHeight;
        const scaledBoxes = detectedBoxes.map((b) => ({
          x: Math.round(b.x * scaleX),
          y: Math.round(b.y * scaleY),
          size: Math.round(b.size * Math.max(scaleX, scaleY))
        }));

        const cropCanvas = document.createElement('canvas');
        cropCanvas.width = 512;
        cropCanvas.height = 512;
        const cropCtx = cropCanvas.getContext('2d', { willReadFrequently: true });

        const centeredBoxes = [];
        const cropBuffers = [];

        try {
          for (const box of scaledBoxes) {
            const size = Math.max(64, Math.min(box.size, Math.max(baseCanvas.width, baseCanvas.height)));
            const centeredBox = { x: box.x, y: box.y, size };
            centeredBoxes.push(centeredBox);

            drawCenteredSquareCrop(baseCanvas, centeredBox, cropCtx, 512);
            const cropImgData = cropCtx.getImageData(0, 0, 512, 512);
            const copy = new Uint8ClampedArray(cropImgData.data);
            cropBuffers.push(copy.buffer);
          }
        } finally {
          disposeCanvas(cropCanvas);
        }

        const workerRes = await this.runWorkerTask(
          {
            type: 'faceRestore',
            crops: cropBuffers,
            progressBase: 50,
            progressSpan: 34
          },
          cropBuffers,
          { onProgress, signal }
        );

        this.activeProvider = workerRes.provider || this.activeProvider;
        restoredFaceBoxes = centeredBoxes;

        const baseCtx = baseCanvas.getContext('2d');
        const restoredCanvas = document.createElement('canvas');
        restoredCanvas.width = 512;
        restoredCanvas.height = 512;
        const restoredCtx = restoredCanvas.getContext('2d');

        const maskedCanvas = document.createElement('canvas');
        maskedCanvas.width = 512;
        maskedCanvas.height = 512;
        const mctx = maskedCanvas.getContext('2d');

        try {
          for (let idx = 0; idx < workerRes.restoredBuffers.length; idx++) {
            const box = centeredBoxes[idx];
            const rgba = new Uint8ClampedArray(workerRes.restoredBuffers[idx]);
            restoredCtx.putImageData(new ImageData(rgba, 512, 512), 0, 0);

            mctx.globalCompositeOperation = 'source-over';
            mctx.clearRect(0, 0, 512, 512);
            mctx.drawImage(restoredCanvas, 0, 0);
            mctx.globalCompositeOperation = 'destination-in';
            mctx.save();
            mctx.translate(256, 256);
            mctx.scale(0.88, 1.0);
            const grad = mctx.createRadialGradient(0, 0, 145, 0, 0, 248);
            grad.addColorStop(0, 'rgba(0,0,0,1)');
            grad.addColorStop(0.68, 'rgba(0,0,0,0.94)');
            grad.addColorStop(1, 'rgba(0,0,0,0)');
            mctx.fillStyle = grad;
            mctx.fillRect(-300, -300, 600, 600);
            mctx.restore();

            baseCtx.save();
            // Natural 78% portrait blend over crisp HD base preserves realistic skin & beard texture
            baseCtx.globalAlpha = 0.78;
            baseCtx.imageSmoothingEnabled = true;
            baseCtx.imageSmoothingQuality = 'high';
            baseCtx.drawImage(maskedCanvas, 0, 0, 512, 512, box.x, box.y, box.size, box.size);
            baseCtx.restore();
          }
        } finally {
          disposeCanvas(restoredCanvas);
          disposeCanvas(maskedCanvas);
        }
      }

      if (signal?.aborted) {
        disposeCanvas(baseCanvas);
        throw new DOMException('Cancelled', 'AbortError');
      }

      // Step 3: Full-frame multi-scale edge-aware clarity (clothing, edges, mid-ground) + auto dark-selfie recovery
      onProgress?.({
        stage: 'finalize',
        percent: 94,
        title: 'Finalizing HD Photo...',
        subtitle: 'Sharpening full-frame details and balancing lighting',
        extra: 'Almost done'
      });

      const polished = applySmartFrameClarityAndTone(baseCanvas, {
        faceBoxes: restoredFaceBoxes
      });
      disposeCanvas(baseCanvas);

      const finalCanvas = polished.canvas;

      onProgress?.({
        stage: 'done',
        percent: 100,
        title: 'Finalizing HD Photo...',
        subtitle: `${finalCanvas.width}×${finalCanvas.height}px ready`,
        extra: 'Complete'
      });

      // Only report optimization downscale if final output is smaller than original photo
      const finalSmallerThanOriginal =
        finalCanvas.width < sourceCanvas.width || finalCanvas.height < sourceCanvas.height;

      return {
        canvas: finalCanvas,
        faceRestored: shouldRestoreFace,
        wasBrightened: polished.wasBrightened,
        provider: this.activeProvider,
        safetyInfo: {
          ...safe,
          wasDownscaled: finalSmallerThanOriginal
        }
      };
    } finally {
      if (safe.ownsCanvas) {
        disposeCanvas(safe.canvas);
      }
    }
  }

  /**
   * Mode 2: Face & Portrait Enhance (GFPGAN v1.4, lazy-loaded inside Web Worker).
   * Crops tight square head(s) on main thread, transfers 512x512 RGBA buffers zero-copy
   * to `ai-worker.js`, and composites restored face(s) back with portrait-oval feathering.
   */
  async runFaceEnhance(sourceCanvas, { upscaleBackground = false, onProgress, signal } = {}) {
    const mobile = isMobileOrLowMemory();
    const safe = prepareSafeInputCanvas(sourceCanvas, mobile ? 768 : 1024);

    try {
      let baseCanvas;
      if (upscaleBackground) {
        const bgRes = await this.runUpscale(safe.canvas, {
          targetScale: 2,
          signal,
          progressScale: 0.45,
          onProgress
        });
        baseCanvas = bgRes.canvas;
      } else {
        baseCanvas = document.createElement('canvas');
        baseCanvas.width = safe.safeWidth;
        baseCanvas.height = safe.safeHeight;
        baseCanvas.getContext('2d').drawImage(safe.canvas, 0, 0);
      }

      if (signal?.aborted) {
        disposeCanvas(baseCanvas);
        throw new DOMException('Cancelled', 'AbortError');
      }

      const faceBoxes = await detectPortraitFaceBoxes(baseCanvas);
      const cropCanvas = document.createElement('canvas');
      cropCanvas.width = 512;
      cropCanvas.height = 512;
      const cropCtx = cropCanvas.getContext('2d', { willReadFrequently: true });

      const centeredBoxes = [];
      const cropBuffers = [];

      try {
        for (const box of faceBoxes) {
          const size = Math.max(64, Math.min(box.size, Math.max(baseCanvas.width, baseCanvas.height)));
          const centeredBox = { x: box.x, y: box.y, size };
          centeredBoxes.push(centeredBox);

          drawCenteredSquareCrop(baseCanvas, centeredBox, cropCtx, 512);
          const cropImgData = cropCtx.getImageData(0, 0, 512, 512);
          const copy = new Uint8ClampedArray(cropImgData.data);
          cropBuffers.push(copy.buffer);
        }
      } finally {
        disposeCanvas(cropCanvas);
      }

      const workerRes = await this.runWorkerTask(
        {
          type: 'faceRestore',
          crops: cropBuffers,
          progressBase: upscaleBackground ? 45 : 5,
          progressSpan: upscaleBackground ? 35 : 70
        },
        cropBuffers,
        { onProgress, signal }
      );

      this.activeProvider = workerRes.provider || 'wasm';

      // Composite restored 512x512 face(s) seamlessly onto baseCanvas with portrait-oval feathering
      const baseCtx = baseCanvas.getContext('2d');
      const restoredCanvas = document.createElement('canvas');
      restoredCanvas.width = 512;
      restoredCanvas.height = 512;
      const restoredCtx = restoredCanvas.getContext('2d');

      const maskedCanvas = document.createElement('canvas');
      maskedCanvas.width = 512;
      maskedCanvas.height = 512;
      const mctx = maskedCanvas.getContext('2d');

      try {
        for (let idx = 0; idx < workerRes.restoredBuffers.length; idx++) {
          const box = centeredBoxes[idx];
          const rgba = new Uint8ClampedArray(workerRes.restoredBuffers[idx]);
          restoredCtx.putImageData(new ImageData(rgba, 512, 512), 0, 0);

          mctx.globalCompositeOperation = 'source-over';
          mctx.clearRect(0, 0, 512, 512);
          mctx.drawImage(restoredCanvas, 0, 0);
          mctx.globalCompositeOperation = 'destination-in';
          mctx.save();
          mctx.translate(256, 256);
          mctx.scale(0.88, 1.0);
          const grad = mctx.createRadialGradient(0, 0, 145, 0, 0, 248);
          grad.addColorStop(0, 'rgba(0,0,0,1)');
          grad.addColorStop(0.68, 'rgba(0,0,0,0.95)');
          grad.addColorStop(1, 'rgba(0,0,0,0)');
          mctx.fillStyle = grad;
          mctx.fillRect(-300, -300, 600, 600);
          mctx.restore();

          baseCtx.save();
          baseCtx.imageSmoothingEnabled = true;
          baseCtx.imageSmoothingQuality = 'high';
          baseCtx.drawImage(maskedCanvas, 0, 0, 512, 512, box.x, box.y, box.size, box.size);
          baseCtx.restore();
        }
      } finally {
        disposeCanvas(restoredCanvas);
        disposeCanvas(maskedCanvas);
      }

      onProgress?.({
        stage: 'done',
        percent: 100,
        title: 'Finalizing HD Photo...',
        subtitle: `${baseCanvas.width}×${baseCanvas.height}px portrait ready`,
        extra: 'Complete'
      });

      return {
        canvas: baseCanvas,
        provider: this.activeProvider,
        safetyInfo: safe
      };
    } finally {
      if (safe.ownsCanvas) {
        disposeCanvas(safe.canvas);
      }
    }
  }
}
