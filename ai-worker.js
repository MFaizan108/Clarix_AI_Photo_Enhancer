/**
 * Clarix Dedicated ONNX Web Worker (`ai-worker.js`)
 * Runs all ONNX Runtime Web model loading, streaming downloads, Cache API storage,
 * tiled Real-ESRGAN inference, and GFPGAN v1.4 restoration completely off the main UI thread
 * so the browser never freezes or triggers "Page Unresponsive" dialogs.
 */

/* global importScripts, ort */

const ORT_CDN_BASE = 'https://cdn.jsdelivr.net/npm/onnxruntime-web@1.31.1/dist/';
const ORT_SCRIPT_URL = `${ORT_CDN_BASE}ort.webgpu.min.js`;
const MODEL_CACHE_NAME = 'clarix-onnx-models-v1';

const MODEL_REGISTRY = {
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

const sessions = new Map();
const inFlightSessions = new Map();
const activeControllers = new Map();
let ortLoaded = false;
let detectedWebGPU = null;

function ensureOrtLoaded() {
  if (ortLoaded && typeof self.ort !== 'undefined') {
    return self.ort;
  }

  try {
    importScripts(ORT_SCRIPT_URL);
  } catch {
    throw new Error(
      'Unable to prepare the AI Studio right now. Check your internet connection or try Color & Light Fix offline.'
    );
  }

  if (typeof self.ort === 'undefined') {
    throw new Error('Unable to initialize the on-device AI Studio.');
  }

  self.ort.env.wasm.wasmPaths = ORT_CDN_BASE;
  self.ort.env.wasm.simd = true;
  self.ort.env.wasm.numThreads = self.crossOriginIsolated
    ? Math.min(4, self.navigator?.hardwareConcurrency || 2)
    : 1;
  // Already executing inside our dedicated Web Worker — disable nested proxy worker
  self.ort.env.wasm.proxy = false;
  self.ort.env.logLevel = 'error';
  ortLoaded = true;
  return self.ort;
}

async function detectWorkerWebGPU() {
  if (detectedWebGPU !== null) return detectedWebGPU;
  let available = false;
  if (self.navigator && 'gpu' in self.navigator && self.navigator.gpu) {
    try {
      const adapter = await self.navigator.gpu.requestAdapter();
      available = Boolean(adapter);
    } catch {
      available = false;
    }
  }
  detectedWebGPU = available;
  return available;
}

function postProgress(jobId, payload) {
  self.postMessage({ type: 'progress', jobId, ...payload });
}

async function readCachedModel(cacheKey) {
  if (!('caches' in self)) return null;
  try {
    const cache = await self.caches.open(MODEL_CACHE_NAME);
    const match = await cache.match(cacheKey);
    if (!match) return null;
    const buf = await match.arrayBuffer();
    if (buf.byteLength < 100_000) return null;
    return new Uint8Array(buf);
  } catch {
    return null;
  }
}

async function writeCachedModel(cacheKey, bytes) {
  if (!('caches' in self)) return;
  try {
    const cache = await self.caches.open(MODEL_CACHE_NAME);
    const res = new Response(bytes, {
      headers: {
        'Content-Type': 'application/octet-stream',
        'Content-Length': String(bytes.byteLength)
      }
    });
    await cache.put(cacheKey, res);
  } catch {
    // Quota exceeded or private browsing — safely skip caching
  }
}

async function fetchModelBytes(modelDef, jobId, signal, progressRange = { start: 0, span: 100 }) {
  const cached = await readCachedModel(modelDef.cacheKey);
  if (cached) {
    postProgress(jobId, {
      stage: 'download',
      percent: Math.round(progressRange.start + progressRange.span),
      title: 'Preparing AI Studio...',
      subtitle: 'Loaded instantly from your device',
      extra: 'On-Device AI'
    });
    return cached;
  }

  let lastError = null;
  for (let i = 0; i < modelDef.urls.length; i++) {
    const rawUrl = modelDef.urls[i];
    const isLocal = rawUrl.startsWith('./');
    const url = isLocal ? new URL(rawUrl, self.location.href).href : rawUrl;

    try {
      if (signal.aborted) throw new DOMException('Cancelled', 'AbortError');

      const response = await fetch(url, { signal, cache: isLocal ? 'no-cache' : 'default' });
      if (!response.ok) {
        lastError = new Error(`HTTP ${response.status}`);
        continue;
      }

      const contentType = (response.headers.get('content-type') || '').toLowerCase();
      if (contentType.includes('text/html') || contentType.includes('text/plain')) {
        lastError = new Error('Unexpected response format');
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
      let lastReportTime = 0;

      while (true) {
        if (signal.aborted) {
          await reader.cancel().catch(() => {});
          throw new DOMException('Cancelled', 'AbortError');
        }
        const { done, value } = await reader.read();
        if (done) break;
        chunks.push(value);
        received += value.byteLength;

        const now = performance.now();
        if (now - lastReportTime > 90 || received >= expectedBytes) {
          lastReportTime = now;
          const frac = Math.min(0.99, received / expectedBytes);
          const pct = Math.round(progressRange.start + frac * progressRange.span);
          postProgress(jobId, {
            stage: 'download',
            percent: pct,
            title: 'Preparing AI Studio...',
            subtitle: 'Setting up instant on-device enhancement (saved for future photos)',
            extra: '100% Private'
          });
        }
      }

      if (received < 100_000) {
        lastError = new Error('Incomplete download');
        continue;
      }

      const combined = new Uint8Array(received);
      let offset = 0;
      for (const chunk of chunks) {
        combined.set(chunk, offset);
        offset += chunk.byteLength;
      }

      if (combined[0] === 0x3c) {
        lastError = new Error('Invalid engine file');
        continue;
      }

      await writeCachedModel(modelDef.cacheKey, combined);
      return combined;
    } catch (err) {
      if (err?.name === 'AbortError') throw err;
      lastError = err;
    }
  }

  throw new Error(
    `Could not prepare the AI Studio right now (${lastError?.message || 'network unavailable'}). Try Color & Light Fix offline.`
  );
}

async function getSession(modelKey, jobId, signal, progressRange) {
  // Persistently reuse cached InferenceSession across multiple photos (skip download & recompile)
  if (sessions.has(modelKey)) {
    postProgress(jobId, {
      stage: 'init',
      percent: Math.max(10, Math.round(progressRange.start + progressRange.span * 0.4)),
      title: 'Preparing AI Studio...',
      subtitle: 'Using warmed on-device AI session',
      extra: 'Instant Ready'
    });
    return sessions.get(modelKey);
  }

  if (inFlightSessions.has(modelKey)) {
    return inFlightSessions.get(modelKey);
  }

  const loadPromise = (async () => {
    const modelDef = MODEL_REGISTRY[modelKey];
    if (!modelDef) throw new Error('Unknown enhancement engine');

    const ortRuntime = ensureOrtLoaded();
    const hasWebGPU = await detectWorkerWebGPU();
    const modelBytes = await fetchModelBytes(modelDef, jobId, signal, progressRange);

    if (signal.aborted) throw new DOMException('Cancelled', 'AbortError');

    postProgress(jobId, {
      stage: 'init',
      percent: Math.min(82, Math.round(progressRange.start + progressRange.span)),
      title: 'Preparing AI Studio...',
      subtitle: 'Warming up on-device clarity engine',
      extra: 'Almost ready'
    });

    const tryProviders = hasWebGPU ? ['webgpu', 'wasm'] : ['wasm'];
    let session = null;
    let chosenProvider = 'wasm';

    for (const ep of tryProviders) {
      try {
        session = await ortRuntime.InferenceSession.create(modelBytes, {
          executionProviders: [ep],
          graphOptimizationLevel: 'all'
        });
        chosenProvider = ep;
        break;
      } catch (err) {
        if (ep === 'webgpu') {
          console.warn('[Clarix] Switching to compatible on-device engine:', err);
        } else {
          throw err;
        }
      }
    }

    if (!session) {
      throw new Error('Could not start the on-device photo studio.');
    }

    const entry = { session, provider: chosenProvider, def: modelDef };
    sessions.set(modelKey, entry);
    return entry;
  })();

  inFlightSessions.set(modelKey, loadPromise);
  try {
    return await loadPromise;
  } finally {
    inFlightSessions.delete(modelKey);
  }
}

/**
 * Convert RGBA uint8 array into strict RGB NCHW Float32Array [1, 3, H, W].
 */
function rgbaToNCHW(data, width, height, normalizeMode = '0_1') {
  const planeSize = width * height;
  const floatData = new Float32Array(3 * planeSize);

  if (normalizeMode === '-1_1') {
    const inv127_5 = 1.0 / 127.5;
    for (let i = 0, p = 0; i < planeSize; i++, p += 4) {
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

function extractClampedTileRGBA(srcData, srcW, srcH, tileX, tileY, tileW, tileH) {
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
  return out;
}

function boxBlurRGBA(srcData, width, height, radius = 2) {
  const tmp = new Float32Array(width * height * 3);
  const out = new Float32Array(width * height * 3);
  const diam = radius * 2 + 1;
  const invDiam = 1.0 / diam;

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
 * Worker handler: Tiled Real-ESRGAN General x4v3 inference.
 */
async function handleUpscale(msg, signal) {
  const {
    jobId,
    width: inW,
    height: inH,
    targetScale,
    mobile,
    rgbaBuffer,
    progressScale = 1.0,
    tileSizeOverride = null
  } = msg;
  const srcData = new Uint8ClampedArray(rgbaBuffer);

  const { session, provider } = await getSession('upscale', jobId, signal, {
    start: 0,
    span: Math.round(14 * progressScale)
  });

  const ortRuntime = self.ort;
  const inputName = session.inputNames[0];
  const outputName = session.outputNames[0];
  const modelScale = 4;

  // Fast adaptive tile sizing: 512px desktop / 384px mobile (single-tile for Smart HD 512px inputs!)
  const baseTileSize = tileSizeOverride || (mobile ? 384 : 512);
  const overlap = 12;
  const step = Math.max(64, baseTileSize - overlap * 2);

  const cols = Math.max(1, Math.ceil(inW / step));
  const rows = Math.max(1, Math.ceil(inH / step));
  const totalTiles = cols * rows;

  const outW = inW * modelScale;
  const outH = inH * modelScale;
  const totalOutPixels = outW * outH;

  const accR = new Float32Array(totalOutPixels);
  const accG = new Float32Array(totalOutPixels);
  const accB = new Float32Array(totalOutPixels);
  const accW = new Float32Array(totalOutPixels);

  let tileIndex = 0;
  const epLabel = provider === 'webgpu' ? 'WebGPU' : 'WASM';

  for (let row = 0; row < rows; row++) {
    for (let col = 0; col < cols; col++) {
      if (signal.aborted) throw new DOMException('Cancelled', 'AbortError');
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

      const rawPct = 15 + ((tileIndex - 1) / totalTiles) * 78;
      postProgress(jobId, {
        stage: 'tiles',
        percent: Math.round(rawPct * progressScale),
        title: 'Sharpening & Enhancing Details...',
        subtitle: progressScale < 1
          ? 'Boosting photo clarity before portrait refinement'
          : `Enhancing crisp ${targetScale}× HD details`,
        extra: '100% Private'
      });

      const tileRGBA = extractClampedTileRGBA(srcData, inW, inH, tx, ty, tw, th);
      const inputArr = rgbaToNCHW(tileRGBA, tw, th, '0_1');

      let inputTensor = null;
      let outputs = null;
      try {
        inputTensor = new ortRuntime.Tensor('float32', inputArr, [1, 3, th, tw]);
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

  postProgress(jobId, {
    stage: 'finalize',
    percent: Math.round(95 * progressScale),
    title: progressScale < 1 ? 'Sharpening & Enhancing Details...' : 'Finalizing HD Photo...',
    subtitle: progressScale < 1
      ? 'Preparing portrait clarity pass'
      : 'Polishing your crystal-clear HD photo',
    extra: 'Almost done'
  });

  const outRGBA = new Uint8ClampedArray(totalOutPixels * 4);
  for (let i = 0, p = 0; i < totalOutPixels; i++, p += 4) {
    const invW = accW[i] > 0 ? 255.0 / accW[i] : 0;
    outRGBA[p] = Math.round(accR[i] * invW);
    outRGBA[p + 1] = Math.round(accG[i] * invW);
    outRGBA[p + 2] = Math.round(accB[i] * invW);
    outRGBA[p + 3] = 255;
  }

  self.postMessage(
    {
      type: 'result',
      jobId,
      width: outW,
      height: outH,
      provider,
      rgbaBuffer: outRGBA.buffer
    },
    [outRGBA.buffer]
  );
}

/**
 * Worker handler: GFPGAN v1.4 tight 512x512 face restoration + high-frequency texture preservation.
 */
async function handleFaceRestore(msg, signal) {
  const { jobId, crops, progressBase = 5, progressSpan = 75 } = msg;

  const { session, provider } = await getSession('face', jobId, signal, {
    start: progressBase,
    span: progressSpan
  });

  const ortRuntime = self.ort;
  const inputName = session.inputNames[0];
  const outputName = session.outputNames[0];
  const epLabel = provider === 'webgpu' ? 'WebGPU' : 'WASM';

  const restoredBuffers = [];
  const transferList = [];

  for (let idx = 0; idx < crops.length; idx++) {
    if (signal.aborted) throw new DOMException('Cancelled', 'AbortError');

    const pct = Math.min(95, Math.round(82 + ((idx) / Math.max(1, crops.length)) * 13));
    postProgress(jobId, {
      stage: 'tiles',
      percent: pct,
      title: 'Sharpening & Enhancing Details...',
      subtitle: 'Refining facial clarity and natural portrait textures',
      extra: 'Portrait AI'
    });

    const origBytes = new Uint8ClampedArray(crops[idx]);
    // Strict RGB float32 normalized to [-1, 1]: (pixel / 127.5) - 1.0
    const inputArr = rgbaToNCHW(origBytes, 512, 512, '-1_1');

    let inputTensor = null;
    let outputs = null;
    try {
      inputTensor = new ortRuntime.Tensor('float32', inputArr, [1, 3, 512, 512]);
      outputs = await session.run({ [inputName]: inputTensor });
      const outTensor = outputs[outputName];
      const outData = await outTensor.getData();

      // High-frequency detail pass from original crop (original - blurred_original)
      const blurredOrig = boxBlurRGBA(origBytes, 512, 512, 2);
      const plane = 512 * 512;
      const outRGBA = new Uint8ClampedArray(plane * 4);

      // Dual-Zone RGB mean & std-dev skin-tone matching:
      // 1) Upper/mid Face Core (y = 100..280)
      // 2) Chin / Jawline / Neck Transition Zone (y = 265..435)
      // Plus a 16x16 smoothed low-frequency perimeter color lock so there is zero chin/neck separation seam.
      const computeZoneStats = (yStart, yEnd, xStart, xEnd, cx, cy, rx, ry) => {
        let oSR = 0, oSG = 0, oSB = 0, oQR = 0, oQG = 0, oQB = 0;
        let gSR = 0, gSG = 0, gSB = 0, gQR = 0, gQG = 0, gQB = 0;
        let cnt = 0;
        for (let y = yStart; y < yEnd; y += 2) {
          const dy = (y - cy) / ry;
          for (let x = xStart; x < xEnd; x += 2) {
            const dx = (x - cx) / rx;
            if (dx * dx + dy * dy > 1.0) continue;
            const i = y * 512 + x;
            const p = i * 4;
            const or = origBytes[p];
            const og = origBytes[p + 1];
            const ob = origBytes[p + 2];
            const gr = (Math.max(-1.0, Math.min(1.0, outData[i])) + 1.0) * 127.5;
            const gg = (Math.max(-1.0, Math.min(1.0, outData[plane + i])) + 1.0) * 127.5;
            const gb = (Math.max(-1.0, Math.min(1.0, outData[2 * plane + i])) + 1.0) * 127.5;

            oSR += or; oSG += og; oSB += ob;
            oQR += or * or; oQG += og * og; oQB += ob * ob;
            gSR += gr; gSG += gg; gSB += gb;
            gQR += gr * gr; gQG += gg * gg; gQB += gb * gb;
            cnt++;
          }
        }
        const inv = 1.0 / Math.max(1, cnt);
        const oMR = oSR * inv, oMG = oSG * inv, oMB = oSB * inv;
        const gMR = gSR * inv, gMG = gSG * inv, gMB = gSB * inv;
        const oStdR = Math.sqrt(Math.max(1.0, oQR * inv - oMR * oMR));
        const oStdG = Math.sqrt(Math.max(1.0, oQG * inv - oMG * oMG));
        const oStdB = Math.sqrt(Math.max(1.0, oQB * inv - oMB * oMB));
        const gStdR = Math.sqrt(Math.max(1.0, gQR * inv - gMR * gMR));
        const gStdG = Math.sqrt(Math.max(1.0, gQG * inv - gMG * gMG));
        const gStdB = Math.sqrt(Math.max(1.0, gQB * inv - gMB * gMB));
        return {
          oMR, oMG, oMB,
          gMR, gMG, gMB,
          sR: Math.max(0.75, Math.min(1.28, oStdR / Math.max(8.0, gStdR))),
          sG: Math.max(0.75, Math.min(1.28, oStdG / Math.max(8.0, gStdG))),
          sB: Math.max(0.75, Math.min(1.28, oStdB / Math.max(8.0, gStdB)))
        };
      };

      const faceStats = computeZoneStats(96, 284, 128, 384, 256, 196, 128, 102);
      const neckStats = computeZoneStats(260, 444, 128, 384, 256, 344, 134, 98);

      const toneMatchWeight = 0.88;
      const keepRawWeight = 1.0 - toneMatchWeight;
      const detailBlend = 0.40;
      const clampDetail = (d) => Math.max(-28, Math.min(28, d));

      // First pass: apply row-interpolated Face Core <-> Chin/Neck Tone Transform and accumulate 16x16 cell deltas
      const gridDim = 16;
      const cellSize = 512 / gridDim; // 32px
      const cellDiffR = new Float32Array(gridDim * gridDim);
      const cellDiffG = new Float32Array(gridDim * gridDim);
      const cellDiffB = new Float32Array(gridDim * gridDim);
      const tempTone = new Float32Array(plane * 3);

      for (let y = 0; y < 512; y++) {
        // Smooth transition from Face Core (y <= 210) to Chin/Neck Zone (y >= 325)
        const vRaw = Math.max(0.0, Math.min(1.0, (y - 210.0) / 115.0));
        const vMix = vRaw * vRaw * (3.0 - 2.0 * vRaw);

        const gMR = faceStats.gMR * (1.0 - vMix) + neckStats.gMR * vMix;
        const gMG = faceStats.gMG * (1.0 - vMix) + neckStats.gMG * vMix;
        const gMB = faceStats.gMB * (1.0 - vMix) + neckStats.gMB * vMix;
        const oMR = faceStats.oMR * (1.0 - vMix) + neckStats.oMR * vMix;
        const oMG = faceStats.oMG * (1.0 - vMix) + neckStats.oMG * vMix;
        const oMB = faceStats.oMB * (1.0 - vMix) + neckStats.oMB * vMix;
        const sR = faceStats.sR * (1.0 - vMix) + neckStats.sR * vMix;
        const sG = faceStats.sG * (1.0 - vMix) + neckStats.sG * vMix;
        const sB = faceStats.sB * (1.0 - vMix) + neckStats.sB * vMix;

        const gy = y >> 5;
        const rowOff = y * 512;

        for (let x = 0; x < 512; x++) {
          const i = rowOff + x;
          const p = i * 4;
          const gr = (Math.max(-1.0, Math.min(1.0, outData[i])) + 1.0) * 127.5;
          const gg = (Math.max(-1.0, Math.min(1.0, outData[plane + i])) + 1.0) * 127.5;
          const gb = (Math.max(-1.0, Math.min(1.0, outData[2 * plane + i])) + 1.0) * 127.5;

          const tr = gr * keepRawWeight + ((gr - gMR) * sR + oMR) * toneMatchWeight;
          const tg = gg * keepRawWeight + ((gg - gMG) * sG + oMG) * toneMatchWeight;
          const tb = gb * keepRawWeight + ((gb - gMB) * sB + oMB) * toneMatchWeight;

          const t3 = i * 3;
          tempTone[t3] = tr;
          tempTone[t3 + 1] = tg;
          tempTone[t3 + 2] = tb;

          const gIdx = gy * gridDim + (x >> 5);
          cellDiffR[gIdx] += origBytes[p] - tr;
          cellDiffG[gIdx] += origBytes[p + 1] - tg;
          cellDiffB[gIdx] += origBytes[p + 2] - tb;
        }
      }

      const invCellArea = 1.0 / (cellSize * cellSize);
      for (let k = 0; k < gridDim * gridDim; k++) {
        cellDiffR[k] = Math.max(-24.0, Math.min(24.0, cellDiffR[k] * invCellArea));
        cellDiffG[k] = Math.max(-24.0, Math.min(24.0, cellDiffG[k] * invCellArea));
        cellDiffB[k] = Math.max(-24.0, Math.min(24.0, cellDiffB[k] * invCellArea));
      }

      // Second pass: bilinearly blend low-frequency boundary residual across outer chin/neck/collar transition + add HF micro-texture
      const half = 256.0;
      const rx = half * 0.94;
      for (let y = 0; y < 512; y++) {
        const fy = Math.max(0.0, Math.min(gridDim - 1.001, (y + 0.5) / cellSize - 0.5));
        const y0 = Math.floor(fy);
        const y1 = Math.min(gridDim - 1, y0 + 1);
        const wy = fy - y0;

        // Match asymmetric downward radius so residual fades cleanly across neck & collar
        const dyRaw = y + 0.5 - 236.0;
        const ry = dyRaw >= 0.0 ? half * 1.06 : half * 0.90;
        const dySq = (dyRaw / ry) * (dyRaw / ry);

        const rowOff = y * 512;
        for (let x = 0; x < 512; x++) {
          const i = rowOff + x;
          const p = i * 4;
          const bIdx = i * 3;

          const fx = Math.max(0.0, Math.min(gridDim - 1.001, (x + 0.5) / cellSize - 0.5));
          const x0 = Math.floor(fx);
          const x1 = Math.min(gridDim - 1, x0 + 1);
          const wx = fx - x0;

          const c00 = y0 * gridDim + x0;
          const c10 = y0 * gridDim + x1;
          const c01 = y1 * gridDim + x0;
          const c11 = y1 * gridDim + x1;

          const dR = (cellDiffR[c00] * (1 - wx) + cellDiffR[c10] * wx) * (1 - wy) + (cellDiffR[c01] * (1 - wx) + cellDiffR[c11] * wx) * wy;
          const dG = (cellDiffG[c00] * (1 - wx) + cellDiffG[c10] * wx) * (1 - wy) + (cellDiffG[c01] * (1 - wx) + cellDiffG[c11] * wx) * wy;
          const dB = (cellDiffB[c00] * (1 - wx) + cellDiffB[c10] * wx) * (1 - wy) + (cellDiffB[c01] * (1 - wx) + cellDiffB[c11] * wx) * wy;

          const dx = (x + 0.5 - half) / rx;
          const r = Math.sqrt(dx * dx + dySq);
          // Smooth ramp from 0.25 inside face core -> 0.85 along chin/neck/collar perimeter
          const tPerim = Math.max(0.0, Math.min(1.0, (r - 0.36) / 0.56));
          const perimWeight = 0.25 + 0.60 * (tPerim * tPerim * (3.0 - 2.0 * tPerim));

          const hfR = clampDetail(origBytes[p] - blurredOrig[bIdx]) * detailBlend;
          const hfG = clampDetail(origBytes[p + 1] - blurredOrig[bIdx + 1]) * detailBlend;
          const hfB = clampDetail(origBytes[p + 2] - blurredOrig[bIdx + 2]) * detailBlend;

          outRGBA[p] = Math.max(0, Math.min(255, Math.round(tempTone[bIdx] + dR * perimWeight + hfR)));
          outRGBA[p + 1] = Math.max(0, Math.min(255, Math.round(tempTone[bIdx + 1] + dG * perimWeight + hfG)));
          outRGBA[p + 2] = Math.max(0, Math.min(255, Math.round(tempTone[bIdx + 2] + dB * perimWeight + hfB)));
          outRGBA[p + 3] = 255;
        }
      }

      restoredBuffers.push(outRGBA.buffer);
      transferList.push(outRGBA.buffer);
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

  self.postMessage(
    {
      type: 'result',
      jobId,
      provider,
      restoredBuffers
    },
    transferList
  );
}

self.onmessage = async (event) => {
  const msg = event.data;
  if (!msg || !msg.type) return;

  if (msg.type === 'cancel') {
    const ctrl = activeControllers.get(msg.jobId);
    if (ctrl) ctrl.abort();
    return;
  }

  if (msg.type === 'clearSessions') {
    for (const entry of sessions.values()) {
      if (entry.session && typeof entry.session.release === 'function') {
        try { await entry.session.release(); } catch {}
      }
    }
    sessions.clear();
    return;
  }

  const jobId = msg.jobId;
  const controller = new AbortController();
  activeControllers.set(jobId, controller);

  try {
    if (msg.type === 'upscale') {
      await handleUpscale(msg, controller.signal);
    } else if (msg.type === 'faceRestore') {
      await handleFaceRestore(msg, controller.signal);
    } else {
      throw new Error(`Unsupported worker task type: ${msg.type}`);
    }
  } catch (err) {
    self.postMessage({
      type: 'error',
      jobId,
      name: err?.name || 'Error',
      message: err?.message || 'Unable to enhance this photo right now.'
    });
  } finally {
    activeControllers.delete(jobId);
  }
};
