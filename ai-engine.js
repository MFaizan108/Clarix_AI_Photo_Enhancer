/**
 * Clarix AI Engine — 100% Client-Side ONNX Runtime Web Pipeline
 * Supports WebGPU with automatic WASM fallback, streaming model downloads,
 * Cache API persistence, tiled Real-ESRGAN (x2/x4), lazy GFPGAN v1.4 Face Restore,
 * mobile memory safety guard, and strict tensor disposal.
 */

const ORT_WASM_CDN = 'https://cdn.jsdelivr.net/npm/onnxruntime-web@1.31.1/dist/';
const MODEL_CACHE_NAME = 'clarix-onnx-models-v1';

export const MODEL_REGISTRY = {
  upscale: {
    id: 'realesr-general-x4v3',
    label: 'Real-ESRGAN General x4v3',
    approxMB: 4.6,
    scale: 4,
    cacheKey: 'https://clarix.local/models/realesr-general-x4v3.onnx',
    urls: [
      './models/realesr-general-x4v3.onnx',
      'https://huggingface.co/CoderViking/realesr-general-x4v3-onnx/resolve/main/realesr-general-x4v3.onnx',
      'https://huggingface.co/Heliosoph/realesrgan-onnx/resolve/main/realesr-general-x4v3.onnx',
      'https://huggingface.co/momoapps/optimix-models/resolve/main/realesr-general-x4v3.onnx'
    ]
  },
  face: {
    id: 'gfpgan-v1.4',
    label: 'GFPGAN v1.4 (Face Restore)',
    approxMB: 162.4,
    inputSize: 512,
    cacheKey: 'https://clarix.local/models/gfpgan_1.4_w16.onnx',
    urls: [
      './models/gfpgan_1.4_w16.onnx',
      './models/GFPGANv1.4.onnx',
      './models/gfpgan_1.4.onnx',
      'https://huggingface.co/openpixels-app/browser-models/resolve/main/gfpgan_1.4_w16.onnx',
      'https://huggingface.co/facefusion/models-3.0.0/resolve/main/gfpgan_1.4.onnx',
      'https://huggingface.co/Neus/GFPGANv1.4/resolve/main/GFPGANv1.4.onnx'
    ]
  }
};

function nextFrame() {
  return new Promise((resolve) => requestAnimationFrame(() => resolve()));
}

export function isMobileOrLowMemory() {
  const smallScreen = typeof window !== 'undefined' && window.innerWidth < 768;
  const lowMem = typeof navigator !== 'undefined' && navigator.deviceMemory && navigator.deviceMemory <= 4;
  return Boolean(smallScreen || lowMem);
}

/**
 * Wait for global `ort` from deferred CDN script, configure WASM paths safely.
 */
async function ensureOrtReady() {
  const maxWaitMs = 12000;
  const start = performance.now();
  while (typeof window.ort === 'undefined') {
    if (performance.now() - start > maxWaitMs) {
      throw new Error('ONNX Runtime Web failed to load. Check your internet connection or use Instant Color & Denoise offline.');
    }
    await new Promise((r) => setTimeout(r, 80));
  }

  const ort = window.ort;
  ort.env.wasm.wasmPaths = ORT_WASM_CDN;
  ort.env.wasm.simd = true;
  // Multi-threading requires SharedArrayBuffer (COOP/COEP headers). Safely default to 1 on static hosts without COOP/COEP.
  ort.env.wasm.numThreads = self.crossOriginIsolated
    ? Math.min(4, navigator.hardwareConcurrency || 2)
    : 1;
  ort.env.logLevel = 'error';
  return ort;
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
    gpuName,
    mobile: isMobileOrLowMemory()
  };
}

/**
 * Cache API helpers for persistent on-device ONNX model storage.
 */
async function readCachedModel(cacheKey) {
  if (!('caches' in window)) return null;
  try {
    const cache = await caches.open(MODEL_CACHE_NAME);
    const match = await cache.match(cacheKey);
    if (!match) return null;
    const buf = await match.arrayBuffer();
    if (buf.byteLength < 100_000) return null; // guard against corrupted/HTML 404 entries
    return new Uint8Array(buf);
  } catch {
    return null;
  }
}

async function writeCachedModel(cacheKey, bytes) {
  if (!('caches' in window)) return;
  try {
    const cache = await caches.open(MODEL_CACHE_NAME);
    const res = new Response(bytes, {
      headers: {
        'Content-Type': 'application/octet-stream',
        'Content-Length': String(bytes.byteLength)
      }
    });
    await cache.put(cacheKey, res);
  } catch {
    // Quota exceeded or private browsing — safely ignore cache write
  }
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
 * Fetch an ONNX model binary from local `./models/` first, then fallback CDN mirrors,
 * streaming progress cleanly and caching it locally.
 */
async function fetchModelBytes(modelDef, onProgress, signal) {
  // 1. Check Cache API first (instant offline load)
  const cached = await readCachedModel(modelDef.cacheKey);
  if (cached) {
    onProgress?.({
      stage: 'download',
      percent: 100,
      title: `Loaded ${modelDef.label}`,
      subtitle: 'Loaded instantaneously from local device cache',
      extra: `${(cached.byteLength / 1048576).toFixed(1)} MB cached`
    });
    return cached;
  }

  let lastError = null;
  for (let i = 0; i < modelDef.urls.length; i++) {
    const url = modelDef.urls[i];
    const isLocal = url.startsWith('./');
    try {
      if (signal?.aborted) throw new DOMException('Cancelled', 'AbortError');

      const response = await fetch(url, { signal, cache: isLocal ? 'no-cache' : 'default' });
      if (!response.ok) {
        lastError = new Error(`HTTP ${response.status} from ${url}`);
        continue;
      }

      // Guard against SPA/dev-server HTML fallback when a local ./models/*.onnx file is not present
      const contentType = (response.headers.get('content-type') || '').toLowerCase();
      if (contentType.includes('text/html') || contentType.includes('text/plain')) {
        lastError = new Error(`Non-binary response from ${url}`);
        continue;
      }

      const contentLength = Number(response.headers.get('content-length') || 0);
      const expectedBytes = contentLength || Math.round(modelDef.approxMB * 1048576);

      if (!response.body) {
        const buf = new Uint8Array(await response.arrayBuffer());
        if (buf.byteLength < 100_000) continue;
        await writeCachedModel(modelDef.cacheKey, buf);
        return buf;
      }

      const reader = response.body.getReader();
      const chunks = [];
      let received = 0;

      while (true) {
        if (signal?.aborted) {
          await reader.cancel().catch(() => {});
          throw new DOMException('Cancelled', 'AbortError');
        }
        const { done, value } = await reader.read();
        if (done) break;
        chunks.push(value);
        received += value.byteLength;

        const pct = Math.min(99, Math.round((received / expectedBytes) * 100));
        const recvMB = (received / 1048576).toFixed(1);
        const totMB = (expectedBytes / 1048576).toFixed(1);
        onProgress?.({
          stage: 'download',
          percent: pct,
          title: isLocal ? `Loading Local ${modelDef.label}` : `Downloading ${modelDef.label}`,
          subtitle: isLocal ? 'Reading from local ./models folder' : 'One-time download • Cached privately on-device',
          extra: `${recvMB} / ${totMB} MB`
        });
      }

      if (received < 100_000) {
        lastError = new Error(`File too small (${received} bytes) from ${url}`);
        continue;
      }

      const combined = new Uint8Array(received);
      let offset = 0;
      for (const chunk of chunks) {
        combined.set(chunk, offset);
        offset += chunk.byteLength;
      }

      // Verify basic protobuf/ONNX binary signature (not HTML `<` tag)
      if (combined[0] === 0x3c) {
        lastError = new Error(`Received HTML instead of ONNX binary from ${url}`);
        continue;
      }

      await writeCachedModel(modelDef.cacheKey, combined);
      return combined;
    } catch (err) {
      if (err.name === 'AbortError') throw err;
      lastError = err;
    }
  }

  throw new Error(
    `Could not load ${modelDef.label} from local folder or CDN mirrors. (${lastError?.message || 'Network unavailable'})`
  );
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
 * Convert ImageData (RGBA uint8) into NCHW Float32Array [1, 3, H, W] in strict RGB channel order.
 * - '0_1'  : Real-ESRGAN range [0.0, 1.0]
 * - '-1_1' : GFPGAN v1.4 range [-1.0, 1.0] via (pixel / 127.5) - 1.0
 */
function imageDataToNCHW(imageData, normalizeMode = '0_1') {
  const { data, width, height } = imageData;
  const planeSize = width * height;
  const floatData = new Float32Array(3 * planeSize);

  if (normalizeMode === '-1_1') {
    const inv127_5 = 1.0 / 127.5;
    for (let i = 0, p = 0; i < planeSize; i++, p += 4) {
      // Strict RGB channel order normalized to [-1, 1]
      floatData[i] = data[p] * inv127_5 - 1.0;                 // R
      floatData[planeSize + i] = data[p + 1] * inv127_5 - 1.0; // G
      floatData[2 * planeSize + i] = data[p + 2] * inv127_5 - 1.0; // B
    }
  } else {
    const inv255 = 1.0 / 255.0;
    for (let i = 0, p = 0; i < planeSize; i++, p += 4) {
      floatData[i] = data[p] * inv255;                 // R
      floatData[planeSize + i] = data[p + 1] * inv255; // G
      floatData[2 * planeSize + i] = data[p + 2] * inv255; // B
    }
  }
  return floatData;
}

/**
 * Fast separable 2D box blur on RGBA ImageData (used for high-frequency detail extraction).
 */
function boxBlurRGBA(srcData, width, height, radius = 2) {
  const tmp = new Float32Array(width * height * 3);
  const out = new Float32Array(width * height * 3);
  const diam = radius * 2 + 1;
  const invDiam = 1.0 / diam;

  // Horizontal pass
  for (let y = 0; y < height; y++) {
    const rowOff = y * width;
    for (let x = 0; x < width; x++) {
      let r = 0, g = 0, b = 0;
      for (let k = -radius; k <= radius; k++) {
        const sx = Math.max(0, Math.min(width - 1, x + k));
        const sp = (rowOff + sx) * 4;
        r += srcData[sp];
        g += srcData[sp + 1];
        b += srcData[sp + 2];
      }
      const dp = (rowOff + x) * 3;
      tmp[dp] = r * invDiam;
      tmp[dp + 1] = g * invDiam;
      tmp[dp + 2] = b * invDiam;
    }
  }

  // Vertical pass
  for (let y = 0; y < height; y++) {
    for (let x = 0; x < width; x++) {
      let r = 0, g = 0, b = 0;
      for (let k = -radius; k <= radius; k++) {
        const sy = Math.max(0, Math.min(height - 1, y + k));
        const sp = (sy * width + x) * 3;
        r += tmp[sp];
        g += tmp[sp + 1];
        b += tmp[sp + 2];
      }
      const dp = (y * width + x) * 3;
      out[dp] = r * invDiam;
      out[dp + 1] = g * invDiam;
      out[dp + 2] = b * invDiam;
    }
  }
  return out;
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

  // Fast path: box lies fully inside canvas
  if (sx >= 0 && sy >= 0 && sx + size <= w && sy + size <= h) {
    targetCtx.clearRect(0, 0, targetSize, targetSize);
    targetCtx.imageSmoothingEnabled = true;
    targetCtx.imageSmoothingQuality = 'high';
    targetCtx.drawImage(srcCanvas, sx, sy, size, size, 0, 0, targetSize, targetSize);
    return;
  }

  // Edge-padded path: preserve exact face centering when head is near frame edge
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
    // Fill padded backdrop with stretched edge region first, then crisp valid area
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
 * Extract a tile with clamped edge padding so border pixels stay crisp without dark halos.
 */
function extractClampedTile(srcData, srcW, srcH, tileX, tileY, tileW, tileH) {
  const out = new Uint8ClampedArray(tileW * tileH * 4);
  for (let y = 0; y < tileH; y++) {
    const sy = Math.max(0, Math.min(srcH - 1, tileY + y));
    const srcRow = sy * srcW * 4;
    const dstRow = y * tileW * 4;
    for (let x = 0; x < tileW; x++) {
      const sx = Math.max(0, Math.min(srcW - 1, tileX + x));
      const sp = srcRow + sx * 4;
      const dp = dstRow + x * 4;
      out[dp] = srcData[sp];
      out[dp + 1] = srcData[sp + 1];
      out[dp + 2] = srcData[sp + 2];
      out[dp + 3] = 255;
    }
  }
  return new ImageData(out, tileW, tileH);
}

/**
 * Estimate tight square head bounding box for GFPGAN v1.4 restoration (~25% forehead/chin margin):
 * 1) Uses native browser FaceDetector API when available
 * 2) Falls back to a multi-scale sliding-window skin + facial-contrast head detector
 *    so GFPGAN always gets a tight head crop rather than torso/background.
 */
async function detectPortraitFaceBoxes(canvas) {
  const w = canvas.width;
  const h = canvas.height;
  const minDim = Math.min(w, h);

  // 1. Native FaceDetector API (tight square head crop with ~25% forehead/chin margin)
  if (typeof window.FaceDetector === 'function') {
    try {
      const detector = new window.FaceDetector({ fastMode: true, maxDetectedFaces: 3 });
      const faces = await detector.detect(canvas);
      if (faces && faces.length > 0) {
        return faces.map((f) => {
          const b = f.boundingBox;
          // ~25% margin around forehead & chin (1.28x tight face box)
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
    } catch {
      // Fallback below
    }
  }

  // 2. Multi-scale sliding-window head detector on a fast 128px thumbnail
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

  // Build integral images for skin mask & dark-feature contrast (eyes/brows/mouth)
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

      // Inclusive multi-tone skin gamut (covers light, olive, brown & dark skin tones)
      const isSkin =
        cb >= 75 && cb <= 128 &&
        cr >= 132 && cr <= 176 &&
        r > 42 && g > 24 && b > 16 &&
        r >= g * 0.92 && (r - b) > 10 &&
        lum > 35 && lum < 245
          ? 1.0
          : 0.0;

      // Horizontal + vertical local luminance contrast (picks up eyes, brows, beard & nose)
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
    // Search upper 75% of image where portrait heads reside
    const maxY = Math.max(0, Math.min(sh - boxS, Math.round(sh * 0.72 - boxS * 0.5)));

    for (let y = 0; y <= maxY; y += step) {
      for (let x = 0; x <= sw - boxS; x += step) {
        // Core face region (center 64% horizontally, 18%..82% vertically)
        const coreSkin = rectMean(
          skinInt,
          x + boxS * 0.18,
          y + boxS * 0.18,
          x + boxS * 0.82,
          y + boxS * 0.82
        );
        if (coreSkin < 0.22) continue;

        // Eye/brow/mouth facial detail density inside the core face
        const faceDetail = rectMean(
          edgeInt,
          x + boxS * 0.16,
          y + boxS * 0.24,
          x + boxS * 0.84,
          y + boxS * 0.78
        );

        // Penalize uniform warm background / torso slabs where left & right flanks are also solid skin
        const outerPad = boxS * 0.28;
        const leftSkin = x > 2 ? rectMean(skinInt, x - outerPad, y + boxS * 0.15, x, y + boxS * 0.85) : 0;
        const rightSkin = x + boxS < sw - 2 ? rectMean(skinInt, x + boxS, y + boxS * 0.15, x + boxS + outerPad, y + boxS * 0.85) : 0;
        const surroundSkin = 0.5 * (leftSkin + rightSkin);

        // Portrait prior: faces usually sit near horizontal center and upper-mid vertical band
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

  if (bestBox && bestScore > 0.16) {
    // Expand tight detected face cluster by ~25% forehead/chin margin (1.26x)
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

  // Tight upper-center portrait fallback (~58% of min side, never full torso/background)
  const fallbackSize = Math.round(minDim * 0.58);
  return [{
    x: Math.round((w - fallbackSize) * 0.5),
    y: Math.round(Math.max(0, h * 0.08)),
    size: fallbackSize,
    detectedByApi: false
  }];
}

/**
 * Main ONNX AI Session Manager
 */
export class ClarixAIEngine {
  constructor() {
    this.sessions = new Map();
    this.activeProvider = 'wasm';
    this.capabilities = null;
  }

  async init() {
    this.capabilities = await detectRuntimeCapabilities();
    this.activeProvider = this.capabilities.webgpu ? 'webgpu' : 'wasm';
    return this.capabilities;
  }

  async getSession(modelKey, onProgress, signal) {
    if (this.sessions.has(modelKey)) {
      return this.sessions.get(modelKey);
    }

    const modelDef = MODEL_REGISTRY[modelKey];
    if (!modelDef) throw new Error(`Unknown model key: ${modelKey}`);

    const ort = await ensureOrtReady();
    const modelBytes = await fetchModelBytes(modelDef, onProgress, signal);

    if (signal?.aborted) throw new DOMException('Cancelled', 'AbortError');

    onProgress?.({
      stage: 'init',
      percent: 12,
      title: `Initializing ${modelDef.label}`,
      subtitle: this.capabilities?.webgpu
        ? 'Compiling WebGPU neural shaders…'
        : 'Preparing WebAssembly SIMD runtime…',
      extra: this.capabilities?.webgpu ? 'WebGPU' : 'WASM'
    });
    await nextFrame();

    const tryProviders = this.capabilities?.webgpu ? ['webgpu', 'wasm'] : ['wasm'];
    let session = null;
    let chosenProvider = 'wasm';

    for (const ep of tryProviders) {
      try {
        session = await ort.InferenceSession.create(modelBytes, {
          executionProviders: [ep],
          graphOptimizationLevel: 'all'
        });
        chosenProvider = ep;
        break;
      } catch (err) {
        if (ep === 'webgpu') {
          console.warn('[Clarix] WebGPU session creation failed, falling back to WASM:', err);
        } else {
          throw err;
        }
      }
    }

    if (!session) {
      throw new Error(`Failed to initialize ONNX session for ${modelDef.label}.`);
    }

    this.activeProvider = chosenProvider;
    const entry = { session, provider: chosenProvider, def: modelDef };
    this.sessions.set(modelKey, entry);
    return entry;
  }

  /**
   * Mode 1: HD Upscale & Unblur (Real-ESRGAN General x4v3) with overlap tiling & feathering.
   */
  async runUpscale(sourceCanvas, { targetScale = 4, onProgress, signal } = {}) {
    const mobile = isMobileOrLowMemory();
    const safe = prepareSafeInputCanvas(sourceCanvas, mobile ? 768 : 1024);

    try {
      const { session, provider } = await this.getSession('upscale', onProgress, signal);
      const ort = window.ort;
      const inputName = session.inputNames[0];
      const outputName = session.outputNames[0];
      const modelScale = 4;

      const inW = safe.safeWidth;
      const inH = safe.safeHeight;
      const srcCtx = safe.canvas.getContext('2d', { willReadFrequently: true });
      const srcData = srcCtx.getImageData(0, 0, inW, inH).data;

      // Fast WASM-optimized adaptive tile sizing: 384px desktop, 256px mobile, 12px overlap
      // Processes ~640-720px images in 4 tiles instead of 12 (~3x faster on WASM CPU)
      const baseTileSize = mobile ? 256 : 384;
      const overlap = 12;
      const step = Math.max(64, baseTileSize - overlap * 2);

      const cols = Math.max(1, Math.ceil(inW / step));
      const rows = Math.max(1, Math.ceil(inH / step));
      const totalTiles = cols * rows;

      const outW = inW * modelScale;
      const outH = inH * modelScale;
      const totalOutPixels = outW * outH;

      // Float32 accumulators for seamless feathered overlap blending
      const accR = new Float32Array(totalOutPixels);
      const accG = new Float32Array(totalOutPixels);
      const accB = new Float32Array(totalOutPixels);
      const accW = new Float32Array(totalOutPixels);

      let tileIndex = 0;
      const epLabel = provider === 'webgpu' ? 'WebGPU' : 'WASM';

      for (let row = 0; row < rows; row++) {
        for (let col = 0; col < cols; col++) {
          if (signal?.aborted) throw new DOMException('Cancelled', 'AbortError');
          tileIndex++;

          const x0 = col * step;
          const y0 = row * step;
          const coreW = Math.min(step, inW - x0);
          const coreH = Math.min(step, inH - y0);

          const padLeft = col > 0 ? overlap : 0;
          const padTop = row > 0 ? overlap : 0;
          const padRight = col < cols - 1 ? overlap : 0;
          const padBottom = row < rows - 1 ? overlap : 0;

          const tx = Math.max(0, x0 - padLeft);
          const ty = Math.max(0, y0 - padTop);
          const tw = Math.min(inW - tx, coreW + padLeft + padRight);
          const th = Math.min(inH - ty, coreH + padTop + padBottom);

          const pct = Math.round(15 + ((tileIndex - 1) / totalTiles) * 78);
          onProgress?.({
            stage: 'tiles',
            percent: pct,
            title: `Upscaling ${targetScale}× HD…`,
            subtitle: `Processing tile ${tileIndex} of ${totalTiles} (${tw}×${th}px)`,
            extra: `${epLabel} • Tile ${tileIndex}/${totalTiles}`
          });
          await nextFrame();

          const tileImgData = extractClampedTile(srcData, inW, inH, tx, ty, tw, th);
          const inputArr = imageDataToNCHW(tileImgData, '0_1');

          let inputTensor = null;
          let outputs = null;
          try {
            inputTensor = new ort.Tensor('float32', inputArr, [1, 3, th, tw]);
            outputs = await session.run({ [inputName]: inputTensor });
            const outTensor = outputs[outputName];
            const outData = await outTensor.getData();

            const outTileW = tw * modelScale;
            const outTileH = th * modelScale;
            const plane = outTileW * outTileH;
            const feather = overlap * modelScale;

            const destBaseX = tx * modelScale;
            const destBaseY = ty * modelScale;

            for (let y = 0; y < outTileH; y++) {
              const gy = destBaseY + y;
              if (gy >= outH) continue;

              // Smooth linear feather weight on overlapping borders
              let wy = 1.0;
              if (padTop > 0 && y < feather) wy = Math.min(wy, (y + 1) / (feather + 1));
              if (padBottom > 0 && y >= outTileH - feather) wy = Math.min(wy, (outTileH - y) / (feather + 1));

              const rowOffsetSrc = y * outTileW;
              const rowOffsetDst = gy * outW;

              for (let x = 0; x < outTileW; x++) {
                const gx = destBaseX + x;
                if (gx >= outW) continue;

                let wx = 1.0;
                if (padLeft > 0 && x < feather) wx = Math.min(wx, (x + 1) / (feather + 1));
                if (padRight > 0 && x >= outTileW - feather) wx = Math.min(wx, (outTileW - x) / (feather + 1));

                const weight = wx * wy;
                const sp = rowOffsetSrc + x;
                const dp = rowOffsetDst + gx;

                accR[dp] += Math.max(0, Math.min(1, outData[sp])) * weight;
                accG[dp] += Math.max(0, Math.min(1, outData[plane + sp])) * weight;
                accB[dp] += Math.max(0, Math.min(1, outData[2 * plane + sp])) * weight;
                accW[dp] += weight;
              }
            }
          } finally {
            // Strictly dispose all ONNX tensors after every single tile to prevent mobile RAM leaks
            if (inputTensor && typeof inputTensor.dispose === 'function') {
              inputTensor.dispose();
            }
            if (outputs) {
              for (const key of Object.keys(outputs)) {
                if (outputs[key] && typeof outputs[key].dispose === 'function') {
                  outputs[key].dispose();
                }
              }
            }
          }
        }
      }

      onProgress?.({
        stage: 'finalize',
        percent: 96,
        title: 'Finalizing HD Image…',
        subtitle: targetScale === 2 ? 'Supersampling crisp 2× output' : 'Assembling full 4× HD canvas',
        extra: `${epLabel} • Finalizing`
      });
      await nextFrame();

      // Write blended Float32 accumulator into full 4x canvas
      const fullCanvas = document.createElement('canvas');
      fullCanvas.width = outW;
      fullCanvas.height = outH;
      const fullCtx = fullCanvas.getContext('2d');
      const finalImgData = fullCtx.createImageData(outW, outH);
      const dst = finalImgData.data;

      for (let i = 0, p = 0; i < totalOutPixels; i++, p += 4) {
        const invW = accW[i] > 0 ? 255.0 / accW[i] : 0;
        dst[p] = Math.round(accR[i] * invW);
        dst[p + 1] = Math.round(accG[i] * invW);
        dst[p + 2] = Math.round(accB[i] * invW);
        dst[p + 3] = 255;
      }
      fullCtx.putImageData(finalImgData, 0, 0);

      // If user requested 2x, supersample cleanly from 4x -> 2x (sharper than native 2x!)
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

      onProgress?.({
        stage: 'done',
        percent: 100,
        title: 'Enhancement Complete',
        subtitle: `${resultCanvas.width}×${resultCanvas.height}px ready`,
        extra: epLabel
      });

      return {
        canvas: resultCanvas,
        provider,
        safetyInfo: safe
      };
    } finally {
      if (safe.ownsCanvas) {
        disposeCanvas(safe.canvas);
      }
    }
  }

  /**
   * Mode 2: Face & Portrait Enhance (Remini-style GFPGAN v1.4, lazy-loaded).
   * Uses tight square head cropping (~25% forehead/chin margin), strict RGB [-1, 1]
   * normalization/denormalization, high-frequency natural texture preservation
   * (`original - blurred_original`) for realistic pores/beard detail, and optional 2x background upscale.
   */
  async runFaceEnhance(sourceCanvas, { upscaleBackground = false, onProgress, signal } = {}) {
    const mobile = isMobileOrLowMemory();
    const safe = prepareSafeInputCanvas(sourceCanvas, mobile ? 768 : 1024);

    try {
      // Step 1: Prepare base canvas (fast direct copy by default, or optional 2x Real-ESRGAN background)
      let baseCanvas;
      if (upscaleBackground) {
        const bgRes = await this.runUpscale(safe.canvas, {
          targetScale: 2,
          signal,
          onProgress: (p) => {
            onProgress?.({
              ...p,
              percent: Math.round(p.percent * 0.45),
              title: p.stage === 'download' ? p.title : 'Enhancing Portrait Background…'
            });
          }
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

      // Step 2: Lazy-load GFPGAN v1.4 ONNX model
      const { session, provider } = await this.getSession(
        'face',
        (p) => {
          const basePct = upscaleBackground ? 45 : 5;
          const spanPct = upscaleBackground ? 35 : 70;
          onProgress?.({
            ...p,
            percent: p.stage === 'download'
              ? Math.round(basePct + (p.percent / 100) * spanPct)
              : 80
          });
        },
        signal
      );

      const ort = window.ort;
      const inputName = session.inputNames[0];
      const outputName = session.outputNames[0];
      const epLabel = provider === 'webgpu' ? 'WebGPU' : 'WASM';

      onProgress?.({
        stage: 'tiles',
        percent: 84,
        title: 'Detecting & Restoring Face…',
        subtitle: 'Running GFPGAN v1.4 tight head restoration (512×512)',
        extra: `${epLabel} • GFPGAN`
      });
      await nextFrame();

      const faceBoxes = await detectPortraitFaceBoxes(baseCanvas);
      const baseCtx = baseCanvas.getContext('2d', { willReadFrequently: true });

      const faceCropCanvas = document.createElement('canvas');
      faceCropCanvas.width = 512;
      faceCropCanvas.height = 512;
      const cropCtx = faceCropCanvas.getContext('2d', { willReadFrequently: true });

      const restoredFaceCanvas = document.createElement('canvas');
      restoredFaceCanvas.width = 512;
      restoredFaceCanvas.height = 512;
      const restoredCtx = restoredFaceCanvas.getContext('2d');

      try {
        for (let idx = 0; idx < faceBoxes.length; idx++) {
          if (signal?.aborted) throw new DOMException('Cancelled', 'AbortError');

          const box = faceBoxes[idx];
          const size = Math.max(64, Math.min(box.size, Math.max(baseCanvas.width, baseCanvas.height)));
          const centeredBox = { x: box.x, y: box.y, size };

          // Smooth high-quality centered 512x512 tight head crop (preserves face alignment)
          drawCenteredSquareCrop(baseCanvas, centeredBox, cropCtx, 512);

          const cropImgData = cropCtx.getImageData(0, 0, 512, 512);
          // Strict RGB float32 normalized to [-1, 1]: (pixel / 127.5) - 1.0
          const inputArr = imageDataToNCHW(cropImgData, '-1_1');

          let inputTensor = null;
          let outputs = null;
          try {
            inputTensor = new ort.Tensor('float32', inputArr, [1, 3, 512, 512]);
            outputs = await session.run({ [inputName]: inputTensor });
            const outTensor = outputs[outputName];
            const outData = await outTensor.getData();

            // High-frequency detail pass from original crop (original - blurred_original)
            // Preserves natural skin pores, beard hairs & micro-texture so output never looks waxy
            const blurredOrig = boxBlurRGBA(cropImgData.data, 512, 512, 2);
            const origBytes = cropImgData.data;

            const outImg = restoredCtx.createImageData(512, 512);
            const dst = outImg.data;
            const plane = 512 * 512;

            // Compute subtle RGB tone match over center face to prevent lighting shift
            let origMeanR = 0, origMeanG = 0, origMeanB = 0;
            let genMeanR = 0, genMeanG = 0, genMeanB = 0;
            let sampleCount = 0;
            for (let y = 128; y < 384; y += 4) {
              for (let x = 128; x < 384; x += 4) {
                const i = y * 512 + x;
                const p = i * 4;
                origMeanR += origBytes[p];
                origMeanG += origBytes[p + 1];
                origMeanB += origBytes[p + 2];
                genMeanR += (Math.max(-1, Math.min(1, outData[i])) + 1.0) * 127.5;
                genMeanG += (Math.max(-1, Math.min(1, outData[plane + i])) + 1.0) * 127.5;
                genMeanB += (Math.max(-1, Math.min(1, outData[2 * plane + i])) + 1.0) * 127.5;
                sampleCount++;
              }
            }
            const shiftR = Math.max(-14, Math.min(14, ((origMeanR - genMeanR) / sampleCount) * 0.45));
            const shiftG = Math.max(-14, Math.min(14, ((origMeanG - genMeanG) / sampleCount) * 0.45));
            const shiftB = Math.max(-14, Math.min(14, ((origMeanB - genMeanB) / sampleCount) * 0.45));

            const detailBlend = 0.42;
            const clampDetail = (d) => Math.max(-28, Math.min(28, d));

            for (let i = 0, p = 0, bIdx = 0; i < plane; i++, p += 4, bIdx += 3) {
              // Strict RGB [-1, 1] -> [0, 255] denormalization
              const gr = (Math.max(-1.0, Math.min(1.0, outData[i])) + 1.0) * 127.5;
              const gg = (Math.max(-1.0, Math.min(1.0, outData[plane + i])) + 1.0) * 127.5;
              const gb = (Math.max(-1.0, Math.min(1.0, outData[2 * plane + i])) + 1.0) * 127.5;

              // Original high-frequency micro-texture (pores, beard, eyelashes)
              const hfR = clampDetail(origBytes[p] - blurredOrig[bIdx]) * detailBlend;
              const hfG = clampDetail(origBytes[p + 1] - blurredOrig[bIdx + 1]) * detailBlend;
              const hfB = clampDetail(origBytes[p + 2] - blurredOrig[bIdx + 2]) * detailBlend;

              dst[p] = Math.max(0, Math.min(255, Math.round(gr + shiftR + hfR)));
              dst[p + 1] = Math.max(0, Math.min(255, Math.round(gg + shiftG + hfG)));
              dst[p + 2] = Math.max(0, Math.min(255, Math.round(gb + shiftB + hfB)));
              dst[p + 3] = 255;
            }
            restoredCtx.putImageData(outImg, 0, 0);

            // Apply soft portrait-oval feather mask so restored head blends seamlessly with zero edge halo
            const maskedCanvas = document.createElement('canvas');
            maskedCanvas.width = 512;
            maskedCanvas.height = 512;
            const mctx = maskedCanvas.getContext('2d');
            mctx.drawImage(restoredFaceCanvas, 0, 0);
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
            baseCtx.drawImage(maskedCanvas, 0, 0, 512, 512, centeredBox.x, centeredBox.y, size, size);
            baseCtx.restore();

            disposeCanvas(maskedCanvas);
          } finally {
            if (inputTensor && typeof inputTensor.dispose === 'function') {
              inputTensor.dispose();
            }
            if (outputs) {
              for (const k of Object.keys(outputs)) {
                if (outputs[k] && typeof outputs[k].dispose === 'function') {
                  outputs[k].dispose();
                }
              }
            }
          }
        }
      } finally {
        disposeCanvas(faceCropCanvas);
        disposeCanvas(restoredFaceCanvas);
      }

      onProgress?.({
        stage: 'done',
        percent: 100,
        title: 'Face Restoration Complete',
        subtitle: `${baseCanvas.width}×${baseCanvas.height}px portrait restored`,
        extra: epLabel
      });

      return {
        canvas: baseCanvas,
        provider,
        safetyInfo: safe
      };
    } finally {
      if (safe.ownsCanvas) {
        disposeCanvas(safe.canvas);
      }
    }
  }
}
