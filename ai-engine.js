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
 * Convert ImageData (RGBA uint8) into NCHW Float32Array [1, 3, H, W]
 */
function imageDataToNCHW(imageData, normalizeMode = '0_1') {
  const { data, width, height } = imageData;
  const planeSize = width * height;
  const floatData = new Float32Array(3 * planeSize);

  if (normalizeMode === '-1_1') {
    for (let i = 0, p = 0; i < planeSize; i++, p += 4) {
      floatData[i] = data[p] / 127.5 - 1.0;
      floatData[planeSize + i] = data[p + 1] / 127.5 - 1.0;
      floatData[2 * planeSize + i] = data[p + 2] / 127.5 - 1.0;
    }
  } else {
    const inv255 = 1.0 / 255.0;
    for (let i = 0, p = 0; i < planeSize; i++, p += 4) {
      floatData[i] = data[p] * inv255;
      floatData[planeSize + i] = data[p + 1] * inv255;
      floatData[2 * planeSize + i] = data[p + 2] * inv255;
    }
  }
  return floatData;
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
 * Estimate primary face bounding box for GFPGAN restoration:
 * 1) Uses native browser FaceDetector API when available
 * 2) Falls back to intelligent skin-chroma / center-portrait box estimation
 */
async function detectPortraitFaceBoxes(canvas) {
  const w = canvas.width;
  const h = canvas.height;

  // Attempt native FaceDetector API (Chromium / Android Chrome experimental)
  if (typeof window.FaceDetector === 'function') {
    try {
      const detector = new window.FaceDetector({ fastMode: true, maxDetectedFaces: 3 });
      const faces = await detector.detect(canvas);
      if (faces && faces.length > 0) {
        return faces.map((f) => {
          const b = f.boundingBox;
          const size = Math.max(b.width, b.height) * 1.55;
          const cx = b.x + b.width * 0.5;
          const cy = b.y + b.height * 0.46;
          return {
            x: Math.round(cx - size * 0.5),
            y: Math.round(cy - size * 0.5),
            size: Math.round(size),
            detectedByApi: true
          };
        });
      }
    } catch {
      // Fallback below
    }
  }

  // Fallback: YCbCr skin-tone cluster centroid inside central portrait region
  const sampleSize = 128;
  const scale = sampleSize / Math.max(w, h);
  const sw = Math.max(16, Math.round(w * scale));
  const sh = Math.max(16, Math.round(h * scale));
  const tmp = document.createElement('canvas');
  tmp.width = sw;
  tmp.height = sh;
  const tctx = tmp.getContext('2d', { willReadFrequently: true });
  tctx.drawImage(canvas, 0, 0, sw, sh);
  const pixels = tctx.getImageData(0, 0, sw, sh).data;
  disposeCanvas(tmp);

  let sumX = 0;
  let sumY = 0;
  let count = 0;
  let minX = sw;
  let maxX = 0;
  let minY = sh;
  let maxY = 0;

  for (let y = Math.floor(sh * 0.06); y < Math.floor(sh * 0.85); y++) {
    for (let x = Math.floor(sw * 0.12); x < Math.floor(sw * 0.88); x++) {
      const idx = (y * sw + x) * 4;
      const r = pixels[idx];
      const g = pixels[idx + 1];
      const b = pixels[idx + 2];
      // Standard YCbCr skin gamut
      const cb = 128 - 0.168736 * r - 0.331264 * g + 0.5 * b;
      const cr = 128 + 0.5 * r - 0.418688 * g - 0.081312 * b;
      if (cb >= 77 && cb <= 127 && cr >= 133 && cr <= 173 && r > 60) {
        sumX += x;
        sumY += y;
        count++;
        if (x < minX) minX = x;
        if (x > maxX) maxX = x;
        if (y < minY) minY = y;
        if (y > maxY) maxY = y;
      }
    }
  }

  const totalSamplePx = sw * sh;
  if (count > totalSamplePx * 0.035 && count < totalSamplePx * 0.72) {
    const cx = (sumX / count) / scale;
    const cy = (sumY / count) / scale;
    const bw = ((maxX - minX) / scale);
    const bh = ((maxY - minY) / scale);
    const boxSize = Math.min(Math.max(w, h), Math.max(Math.min(w, h) * 0.52, Math.max(bw, bh) * 1.48));
    return [{
      x: Math.round(cx - boxSize * 0.5),
      y: Math.round(cy - boxSize * 0.52),
      size: Math.round(boxSize),
      detectedByApi: false
    }];
  }

  // Portrait full-frame square fallback centered slightly above middle
  const size = Math.min(w, h);
  return [{
    x: Math.round((w - size) * 0.5),
    y: Math.round(Math.max(0, (h - size) * 0.28)),
    size,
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

      // Adaptive tile sizing: 256px desktop, 192px mobile, 16px overlap
      const baseTileSize = mobile ? 192 : 256;
      const overlap = 16;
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
   * Optionally upscales background 2x first, then restores portrait face(s) at 512x512
   * with feathered elliptical compositing.
   */
  async runFaceEnhance(sourceCanvas, { upscaleBackground = true, onProgress, signal } = {}) {
    const mobile = isMobileOrLowMemory();
    const safe = prepareSafeInputCanvas(sourceCanvas, mobile ? 768 : 1024);

    try {
      // Step 1: Prepare crisp base canvas (either 2x Real-ESRGAN background or 2x high-quality resize)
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
          onProgress?.({
            ...p,
            percent: p.stage === 'download'
              ? Math.round(45 + p.percent * 0.35)
              : 82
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
        subtitle: 'Running GFPGAN v1.4 neural portrait reconstruction (512×512)',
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
          // Clamp crop square cleanly within canvas bounds
          const size = Math.max(64, Math.min(box.size, baseCanvas.width, baseCanvas.height));
          const sx = Math.max(0, Math.min(baseCanvas.width - size, box.x));
          const sy = Math.max(0, Math.min(baseCanvas.height - size, box.y));

          cropCtx.clearRect(0, 0, 512, 512);
          cropCtx.imageSmoothingEnabled = true;
          cropCtx.imageSmoothingQuality = 'high';
          cropCtx.drawImage(baseCanvas, sx, sy, size, size, 0, 0, 512, 512);

          const cropImgData = cropCtx.getImageData(0, 0, 512, 512);
          const inputArr = imageDataToNCHW(cropImgData, '-1_1');

          let inputTensor = null;
          let outputs = null;
          try {
            inputTensor = new ort.Tensor('float32', inputArr, [1, 3, 512, 512]);
            outputs = await session.run({ [inputName]: inputTensor });
            const outTensor = outputs[outputName];
            const outData = await outTensor.getData();

            const outImg = restoredCtx.createImageData(512, 512);
            const dst = outImg.data;
            const plane = 512 * 512;
            for (let i = 0, p = 0; i < plane; i++, p += 4) {
              const r = (outData[i] + 1.0) * 127.5;
              const g = (outData[plane + i] + 1.0) * 127.5;
              const b = (outData[2 * plane + i] + 1.0) * 127.5;
              dst[p] = Math.max(0, Math.min(255, Math.round(r)));
              dst[p + 1] = Math.max(0, Math.min(255, Math.round(g)));
              dst[p + 2] = Math.max(0, Math.min(255, Math.round(b)));
              dst[p + 3] = 255;
            }
            restoredCtx.putImageData(outImg, 0, 0);

            // Apply soft elliptical radial feather mask so restored portrait blends invisibly into background
            const maskedCanvas = document.createElement('canvas');
            maskedCanvas.width = 512;
            maskedCanvas.height = 512;
            const mctx = maskedCanvas.getContext('2d');
            mctx.drawImage(restoredFaceCanvas, 0, 0);
            mctx.globalCompositeOperation = 'destination-in';
            const grad = mctx.createRadialGradient(256, 256, 150, 256, 256, 254);
            grad.addColorStop(0, 'rgba(0,0,0,1)');
            grad.addColorStop(0.72, 'rgba(0,0,0,0.96)');
            grad.addColorStop(1, 'rgba(0,0,0,0)');
            mctx.fillStyle = grad;
            mctx.fillRect(0, 0, 512, 512);

            baseCtx.save();
            baseCtx.imageSmoothingEnabled = true;
            baseCtx.imageSmoothingQuality = 'high';
            baseCtx.drawImage(maskedCanvas, 0, 0, 512, 512, sx, sy, size, size);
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
