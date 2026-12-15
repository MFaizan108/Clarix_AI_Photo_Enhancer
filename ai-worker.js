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
    ? Math.min(6, Math.max(2, self.navigator?.hardwareConcurrency || 4))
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
      const adapter =
        (await self.navigator.gpu.requestAdapter({ powerPreference: 'high-performance' })) ||
        (await self.navigator.gpu.requestAdapter());
      available = Boolean(adapter);
    } catch {
      available = false;
    }
  }
  detectedWebGPU = available;
  return available;
}

function startProgressHeartbeat(jobId, startPct, endPct, payloadFactory) {
  let cur = startPct;
  const step = Math.max(0.6, (endPct - startPct) / 26);
  const timer = setInterval(() => {
    cur = Math.min(endPct, cur + step);
    postProgress(jobId, {
      ...payloadFactory(),
      percent: Math.round(cur)
    });
  }, 650);
  return () => clearInterval(timer);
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
    console.info(
      `[Clarix AI] ${modelKey} ready on ${chosenProvider} (threads=${ortRuntime.env.wasm.numThreads}, isolated=${Boolean(self.crossOriginIsolated)})`
    );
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

/**
 * Fast separable 1D Gaussian blur for frequency-locked face detail injection.
 * Supports Uint8ClampedArray RGBA (channels = 4) and Float32Array RGB (channels = 3).
 */
function gaussianBlurRGB(srcData, width, height, radius = 10, channels = 3) {
  const sigma = Math.max(1.0, radius * 0.45);
  const twoSigmaSq = 2.0 * sigma * sigma;
  const kernel = new Float32Array(radius * 2 + 1);
  let kSum = 0;
  for (let k = -radius; k <= radius; k++) {
    const w = Math.exp(-(k * k) / twoSigmaSq);
    kernel[k + radius] = w;
    kSum += w;
  }
  for (let i = 0; i < kernel.length; i++) {
    kernel[i] /= kSum;
  }

  const tmp = new Float32Array(width * height * 3);
  const out = new Float32Array(width * height * 3);

  for (let y = 0; y < height; y++) {
    const rowBase = y * width;
    for (let x = 0; x < width; x++) {
      let r = 0, g = 0, b = 0;
      for (let k = -radius; k <= radius; k++) {
        const sx = Math.max(0, Math.min(width - 1, x + k));
        const sp = (rowBase + sx) * channels;
        const kw = kernel[k + radius];
        r += srcData[sp] * kw;
        g += srcData[sp + 1] * kw;
        b += srcData[sp + 2] * kw;
      }
      const dp = (rowBase + x) * 3;
      tmp[dp] = r;
      tmp[dp + 1] = g;
      tmp[dp + 2] = b;
    }
  }

  for (let y = 0; y < height; y++) {
    for (let x = 0; x < width; x++) {
      let r = 0, g = 0, b = 0;
      for (let k = -radius; k <= radius; k++) {
        const sy = Math.max(0, Math.min(height - 1, y + k));
        const sp = (sy * width + x) * 3;
        const kw = kernel[k + radius];
        r += tmp[sp] * kw;
        g += tmp[sp + 1] * kw;
        b += tmp[sp + 2] * kw;
      }
      const dp = (y * width + x) * 3;
      out[dp] = r;
      out[dp + 1] = g;
      out[dp + 2] = b;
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
    tileSizeOverride = null,
    overlapOverride = null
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

  // Fast adaptive tile sizing: 512px desktop / 384px mobile, configurable overlap (default 12px, 32px for Smart HD)
  const baseTileSize = tileSizeOverride || (mobile ? 384 : 512);
  const overlap = Number.isFinite(overlapOverride) ? overlapOverride : 12;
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
      const nextRawPct = 15 + (tileIndex / totalTiles) * 76;
      const tileProgressPayload = () => ({
        stage: 'tiles',
        title: 'Sharpening & Enhancing Details...',
        subtitle: progressScale < 1
          ? 'Boosting photo clarity before portrait refinement'
          : `Enhancing crisp ${targetScale}× HD details`,
        extra: provider === 'webgpu' ? 'GPU Accelerated' : '100% Private'
      });
      postProgress(jobId, {
        ...tileProgressPayload(),
        percent: Math.round(rawPct * progressScale)
      });

      const tileRGBA = extractClampedTileRGBA(srcData, inW, inH, tx, ty, tw, th);
      const inputArr = rgbaToNCHW(tileRGBA, tw, th, '0_1');

      let inputTensor = null;
      let outputs = null;
      const stopBeat = startProgressHeartbeat(
        jobId,
        rawPct * progressScale,
        nextRawPct * progressScale,
        tileProgressPayload
      );
      try {
        inputTensor = new ortRuntime.Tensor('float32', inputArr, [1, 3, th, tw]);
        outputs = await session.run({ [inputName]: inputTensor });
        stopBeat();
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
        stopBeat();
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
  const inferStart = Math.min(82, Math.max(20, progressBase + Math.round(progressSpan * 0.45)));
  const inferEnd = Math.min(94, progressBase + progressSpan);

  for (let idx = 0; idx < crops.length; idx++) {
    if (signal.aborted) throw new DOMException('Cancelled', 'AbortError');

    const slotStart = inferStart + (idx / Math.max(1, crops.length)) * (inferEnd - inferStart);
    const slotEnd = inferStart + ((idx + 1) / Math.max(1, crops.length)) * (inferEnd - inferStart);
    const facePayload = () => ({
      stage: 'tiles',
      title: 'Restoring Portrait Clarity...',
      subtitle: 'Reconstructing crisp eyes, hair, and natural facial detail',
      extra: provider === 'webgpu' ? 'Portrait AI • GPU' : 'Portrait AI'
    });
    postProgress(jobId, {
      ...facePayload(),
      percent: Math.round(slotStart)
    });

    const origBytes = new Uint8ClampedArray(crops[idx]);
    // Strict RGB float32 normalized to [-1, 1]: (pixel / 127.5) - 1.0
    const inputArr = rgbaToNCHW(origBytes, 512, 512, '-1_1');

    let inputTensor = null;
    let outputs = null;
    const stopBeat = startProgressHeartbeat(jobId, slotStart, Math.max(slotStart, slotEnd - 1), facePayload);
    try {
      inputTensor = new ortRuntime.Tensor('float32', inputArr, [1, 3, 512, 512]);
      outputs = await session.run({ [inputName]: inputTensor });
      stopBeat();
      const outTensor = outputs[outputName];
      const outData = await outTensor.getData();

      const plane = 512 * 512;
      const outRGBA = new Uint8ClampedArray(plane * 4);

      // Clean whole-face RGB mean & standard deviation skin-tone matching inside inner face core
      // Keeps 100% of GFPGAN's restored facial sharpness (eyes, brows, nose, lips, beard, hair)
      // while matching the exact person's skin tone and scene lighting with zero color seam.
      let origSumR = 0, origSumG = 0, origSumB = 0;
      let origSqR = 0, origSqG = 0, origSqB = 0;
      let genSumR = 0, genSumG = 0, genSumB = 0;
      let genSqR = 0, genSqG = 0, genSqB = 0;
      let sampleCount = 0;

      for (let y = 110; y < 410; y += 2) {
        const dy = (y - 260) / 150;
        for (let x = 110; x < 402; x += 2) {
          const dx = (x - 256) / 146;
          if (dx * dx + dy * dy > 1.0) continue;

          const i = y * 512 + x;
          const p = i * 4;
          const or = origBytes[p];
          const og = origBytes[p + 1];
          const ob = origBytes[p + 2];
          const gr = (Math.max(-1.0, Math.min(1.0, outData[i])) + 1.0) * 127.5;
          const gg = (Math.max(-1.0, Math.min(1.0, outData[plane + i])) + 1.0) * 127.5;
          const gb = (Math.max(-1.0, Math.min(1.0, outData[2 * plane + i])) + 1.0) * 127.5;

          origSumR += or; origSumG += og; origSumB += ob;
          origSqR += or * or; origSqG += og * og; origSqB += ob * ob;
          genSumR += gr; genSumG += gg; genSumB += gb;
          genSqR += gr * gr; genSqG += gg * gg; genSqB += gb * gb;
          sampleCount++;
        }
      }

      const invN = 1.0 / Math.max(1, sampleCount);
      const origMeanR = origSumR * invN;
      const origMeanG = origSumG * invN;
      const origMeanB = origSumB * invN;
      const genMeanR = genSumR * invN;
      const genMeanG = genSumG * invN;
      const genMeanB = genSumB * invN;

      const origStdR = Math.sqrt(Math.max(1.0, origSqR * invN - origMeanR * origMeanR));
      const origStdG = Math.sqrt(Math.max(1.0, origSqG * invN - origMeanG * origMeanG));
      const origStdB = Math.sqrt(Math.max(1.0, origSqB * invN - origMeanB * origMeanB));
      const genStdR = Math.sqrt(Math.max(1.0, genSqR * invN - genMeanR * genMeanR));
      const genStdG = Math.sqrt(Math.max(1.0, genSqG * invN - genMeanG * genMeanG));
      const genStdB = Math.sqrt(Math.max(1.0, genSqB * invN - genMeanB * genMeanB));

      // Gentle contrast bounds so sharp GFPGAN micro-contrast (lashes, brows, beard) is never flattened
      const scaleR = Math.max(0.84, Math.min(1.20, origStdR / Math.max(8.0, genStdR)));
      const scaleG = Math.max(0.84, Math.min(1.20, origStdG / Math.max(8.0, genStdG)));
      const scaleB = Math.max(0.84, Math.min(1.20, origStdB / Math.max(8.0, genStdB)));

      const toneMatchWeight = 0.78;
      const keepRawWeight = 1.0 - toneMatchWeight;

      for (let i = 0, p = 0; i < plane; i++, p += 4) {
        const gr = (Math.max(-1.0, Math.min(1.0, outData[i])) + 1.0) * 127.5;
        const gg = (Math.max(-1.0, Math.min(1.0, outData[plane + i])) + 1.0) * 127.5;
        const gb = (Math.max(-1.0, Math.min(1.0, outData[2 * plane + i])) + 1.0) * 127.5;

        const mr = (gr - genMeanR) * scaleR + origMeanR;
        const mg = (gg - genMeanG) * scaleG + origMeanG;
        const mb = (gb - genMeanB) * scaleB + origMeanB;

        outRGBA[p] = Math.max(0, Math.min(255, Math.round(gr * keepRawWeight + mr * toneMatchWeight)));
        outRGBA[p + 1] = Math.max(0, Math.min(255, Math.round(gg * keepRawWeight + mg * toneMatchWeight)));
        outRGBA[p + 2] = Math.max(0, Math.min(255, Math.round(gb * keepRawWeight + mb * toneMatchWeight)));
        outRGBA[p + 3] = 255;
      }

      restoredBuffers.push(outRGBA.buffer);
      transferList.push(outRGBA.buffer);
    } finally {
      stopBeat();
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
