/**
 * Clarix Instant Filter Engine — <1s Offline WebGL Auto Color, Bilateral Denoise & Sharpen
 * Balanced tonal curve with highlight protection (soft roll-off above 0.85), natural skin-tone
 * preservation, and automatic Canvas2D CPU fallback.
 */

export const COLOR_PRESETS = {
  studio: {
    label: 'Auto Studio',
    denoiseStrength: 0.38,
    sharpenAmount: 0.42,
    contrastBoost: 1.05,
    vibrance: 0.16,
    shadowLift: 0.08,
    wbStrength: 0.36,
    levelsStrength: 0.32
  },
  vivid: {
    label: 'Vivid Pop',
    denoiseStrength: 0.28,
    sharpenAmount: 0.48,
    contrastBoost: 1.08,
    vibrance: 0.28,
    shadowLift: 0.07,
    wbStrength: 0.40,
    levelsStrength: 0.36
  },
  denoise: {
    label: 'Night Denoise',
    denoiseStrength: 0.78,
    sharpenAmount: 0.30,
    contrastBoost: 1.04,
    vibrance: 0.12,
    shadowLift: 0.15,
    wbStrength: 0.30,
    levelsStrength: 0.26
  },
  crisp: {
    label: 'Crisp Detail',
    denoiseStrength: 0.22,
    sharpenAmount: 0.60,
    contrastBoost: 1.06,
    vibrance: 0.12,
    shadowLift: 0.04,
    wbStrength: 0.30,
    levelsStrength: 0.28
  }
};

/**
 * Analyze image histogram/channels on a fast 128px thumbnail for gentle auto white balance & levels.
 * Strictly bounded so bright backgrounds and skin tones never blow out or wash out to white.
 */
function analyzeImageStats(sourceCanvas) {
  const thumb = document.createElement('canvas');
  const maxDim = 128;
  const scale = Math.min(1, maxDim / Math.max(sourceCanvas.width, sourceCanvas.height));
  thumb.width = Math.max(8, Math.round(sourceCanvas.width * scale));
  thumb.height = Math.max(8, Math.round(sourceCanvas.height * scale));
  const ctx = thumb.getContext('2d', { willReadFrequently: true });
  ctx.drawImage(sourceCanvas, 0, 0, thumb.width, thumb.height);
  const data = ctx.getImageData(0, 0, thumb.width, thumb.height).data;
  thumb.width = 0;
  thumb.height = 0;

  const lumHist = new Uint32Array(256);
  let sumR = 0, sumG = 0, sumB = 0;
  const n = data.length / 4;

  for (let i = 0; i < data.length; i += 4) {
    const r = data[i];
    const g = data[i + 1];
    const b = data[i + 2];
    sumR += r;
    sumG += g;
    sumB += b;
    const lum = Math.min(255, Math.round(0.2126 * r + 0.7152 * g + 0.0722 * b));
    lumHist[lum]++;
  }

  // Conservative 1% black point and 99.5% white point so highlights stay intact
  const lowTarget = n * 0.01;
  const highTarget = n * 0.995;
  let acc = 0;
  let blackPt = 0;
  let whitePt = 255;

  for (let i = 0; i < 256; i++) {
    acc += lumHist[i];
    if (acc >= lowTarget) { blackPt = i; break; }
  }
  acc = 0;
  for (let i = 0; i < 256; i++) {
    acc += lumHist[i];
    if (acc >= highTarget) { whitePt = i; break; }
  }

  // Dampen stretch so already well-exposed photos aren't over-brightened
  const blackNorm = Math.min(0.08, (blackPt / 255) * 0.45);
  const whiteNorm = Math.max(0.92, 1.0 - (1.0 - whitePt / 255) * 0.35);

  const avgR = Math.max(1, sumR / n);
  const avgG = Math.max(1, sumG / n);
  const avgB = Math.max(1, sumB / n);
  const gray = (avgR + avgG + avgB) / 3;

  // Tight gray-world white balance gains to preserve natural skin tones & neutral backgrounds
  const clampGain = (v) => Math.max(0.92, Math.min(1.08, v));
  return {
    blackPt: blackNorm,
    whitePt: Math.max(blackNorm + 0.80, whiteNorm),
    wbGain: [clampGain(gray / avgR), clampGain(gray / avgG), clampGain(gray / avgB)]
  };
}

const VERT_SHADER = `
  attribute vec2 aPos;
  varying vec2 vUv;
  void main() {
    vUv = vec2(aPos.x * 0.5 + 0.5, 1.0 - (aPos.y * 0.5 + 0.5));
    gl_Position = vec4(aPos, 0.0, 1.0);
  }
`;

const FRAG_SHADER = `
  precision highp float;
  uniform sampler2D uTex;
  uniform vec2 uTexel;
  uniform vec3 uWbGain;
  uniform float uWbStrength;
  uniform float uBlackPt;
  uniform float uWhitePt;
  uniform float uLevelsStrength;
  uniform float uDenoise;
  uniform float uSharpen;
  uniform float uContrast;
  uniform float uVibrance;
  uniform float uShadowLift;
  varying vec2 vUv;

  float luma(vec3 c) {
    return dot(c, vec3(0.2126, 0.7152, 0.0722));
  }

  // Soft highlight compression knee above 0.85 so bright skies, studio backdrops & skin highlights never blow out
  vec3 compressHighlights(vec3 c) {
    const float knee = 0.85;
    const float headroom = 0.145;
    vec3 over = max(c - vec3(knee), vec3(0.0));
    vec3 rolled = vec3(knee) + (headroom * over) / (headroom + over);
    return mix(c, rolled, step(vec3(knee), c));
  }

  void main() {
    vec3 center = texture2D(uTex, vUv).rgb;
    float origLuma = luma(center);

    // 1. Edge-preserving 5x5 bilateral denoise + local blur for unsharp mask
    vec3 bilatSum = vec3(0.0);
    float bilatWeight = 0.0;
    vec3 blurSum = vec3(0.0);
    float blurWeight = 0.0;

    float rangeSigma = mix(0.035, 0.14, uDenoise);
    float invTwoRangeSq = 1.0 / (2.0 * rangeSigma * rangeSigma);

    for (int dy = -2; dy <= 2; dy++) {
      for (int dx = -2; dx <= 2; dx++) {
        vec2 off = vec2(float(dx), float(dy)) * uTexel;
        vec3 s = texture2D(uTex, clamp(vUv + off, 0.0, 1.0)).rgb;
        float distSq = float(dx * dx + dy * dy);
        float spatialW = exp(-distSq / 4.5);

        vec3 diff = s - center;
        float colorDistSq = dot(diff, diff);
        float rangeW = exp(-colorDistSq * invTwoRangeSq);
        float w = spatialW * rangeW;

        bilatSum += s * w;
        bilatWeight += w;

        blurSum += s * spatialW;
        blurWeight += spatialW;
      }
    }

    vec3 denoised = mix(center, bilatSum / max(bilatWeight, 0.0001), uDenoise);
    vec3 blurred = blurSum / max(blurWeight, 0.0001);

    // 2. Highlight-protected Unsharp Mask (dampens positive sharpening in bright areas to prevent white halos)
    vec3 detail = clamp(denoised - blurred, vec3(-0.10), vec3(0.10));
    float hiDamp = 1.0 - smoothstep(0.74, 0.95, luma(denoised));
    vec3 posDetail = max(detail, vec3(0.0)) * hiDamp;
    vec3 negDetail = min(detail, vec3(0.0));
    vec3 col = clamp(denoised + (posDetail + negDetail) * uSharpen, 0.0, 1.0);

    // 3. Gentle Auto White Balance (luminance-preserving so highlights never gain extra brightness)
    vec3 wbGain = mix(vec3(1.0), uWbGain, uWbStrength);
    float wbLumaNorm = max(0.85, luma(wbGain));
    col = clamp(col * (wbGain / wbLumaNorm), 0.0, 1.0);

    // 4. Subtle Adaptive Levels blend (bounded range + blended with original to prevent washout)
    vec3 stretched = clamp((col - uBlackPt) / max(0.65, (uWhitePt - uBlackPt)), 0.0, 1.0);
    col = mix(col, stretched, uLevelsStrength);

    // 5. True-shadow-only lift (strictly confined to dark tones below 0.60, zero midtone/highlight washout)
    float y = luma(col);
    float shadowMask = pow(clamp(1.0 - y * 1.65, 0.0, 1.0), 2.4);
    col = col + col * shadowMask * uShadowLift * 0.85;

    // 6. Balanced midtone contrast (1.04 - 1.08) with highlight protection
    vec3 contrasted = (col - 0.5) * uContrast + 0.5;
    float hiProtect = smoothstep(0.78, 0.96, y);
    col = mix(contrasted, col, hiProtect * 0.65);

    // 7. Natural Vibrance (protects already-saturated colors & bright skin tones)
    float maxC = max(col.r, max(col.g, col.b));
    float minC = min(col.r, min(col.g, col.b));
    float sat = maxC - minC;
    float avg = (col.r + col.g + col.b) / 3.0;
    float vibFactor = uVibrance * (1.0 - sat) * (1.0 - hiProtect * 0.5);
    col = mix(vec3(avg), col, 1.0 + vibFactor);

    // 8. Cap maximum luminance lift in bright regions & apply soft highlight compression above 0.85
    float curLuma = luma(col);
    float maxAllowedLuma = min(0.985, origLuma + mix(0.10, 0.02, smoothstep(0.55, 0.92, origLuma)));
    if (curLuma > maxAllowedLuma && curLuma > 0.001) {
      col *= (maxAllowedLuma / curLuma);
    }
    col = clamp(compressHighlights(max(col, vec3(0.0))), 0.0, 1.0);

    gl_FragColor = vec4(col, 1.0);
  }
`;

function compileShader(gl, type, source) {
  const shader = gl.createShader(type);
  gl.shaderSource(shader, source);
  gl.compileShader(shader);
  if (!gl.getShaderParameter(shader, gl.COMPILE_STATUS)) {
    const info = gl.getShaderInfoLog(shader);
    gl.deleteShader(shader);
    throw new Error(`WebGL shader compile failed: ${info}`);
  }
  return shader;
}

function runWebGLFilter(sourceCanvas, preset, stats) {
  const w = sourceCanvas.width;
  const h = sourceCanvas.height;

  const glCanvas = document.createElement('canvas');
  glCanvas.width = w;
  glCanvas.height = h;

  const gl = glCanvas.getContext('webgl', {
    preserveDrawingBuffer: true,
    premultipliedAlpha: false,
    antialias: false
  });
  if (!gl) return null;

  const vs = compileShader(gl, gl.VERTEX_SHADER, VERT_SHADER);
  const fs = compileShader(gl, gl.FRAGMENT_SHADER, FRAG_SHADER);
  const program = gl.createProgram();
  gl.attachShader(program, vs);
  gl.attachShader(program, fs);
  gl.linkProgram(program);

  if (!gl.getProgramParameter(program, gl.LINK_STATUS)) {
    gl.deleteProgram(program);
    return null;
  }

  gl.useProgram(program);
  gl.viewport(0, 0, w, h);

  const quad = new Float32Array([-1, -1, 1, -1, -1, 1, 1, 1]);
  const vbo = gl.createBuffer();
  gl.bindBuffer(gl.ARRAY_BUFFER, vbo);
  gl.bufferData(gl.ARRAY_BUFFER, quad, gl.STATIC_DRAW);

  const aPos = gl.getAttribLocation(program, 'aPos');
  gl.enableVertexAttribArray(aPos);
  gl.vertexAttribPointer(aPos, 2, gl.FLOAT, false, 0, 0);

  const tex = gl.createTexture();
  gl.bindTexture(gl.TEXTURE_2D, tex);
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.LINEAR);
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.LINEAR);
  gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA, gl.RGBA, gl.UNSIGNED_BYTE, sourceCanvas);

  gl.uniform1i(gl.getUniformLocation(program, 'uTex'), 0);
  gl.uniform2f(gl.getUniformLocation(program, 'uTexel'), 1.0 / w, 1.0 / h);
  gl.uniform3fv(gl.getUniformLocation(program, 'uWbGain'), new Float32Array(stats.wbGain));
  gl.uniform1f(gl.getUniformLocation(program, 'uWbStrength'), preset.wbStrength);
  gl.uniform1f(gl.getUniformLocation(program, 'uBlackPt'), stats.blackPt);
  gl.uniform1f(gl.getUniformLocation(program, 'uWhitePt'), stats.whitePt);
  gl.uniform1f(gl.getUniformLocation(program, 'uLevelsStrength'), preset.levelsStrength);
  gl.uniform1f(gl.getUniformLocation(program, 'uDenoise'), preset.denoiseStrength);
  gl.uniform1f(gl.getUniformLocation(program, 'uSharpen'), preset.sharpenAmount);
  gl.uniform1f(gl.getUniformLocation(program, 'uContrast'), preset.contrastBoost);
  gl.uniform1f(gl.getUniformLocation(program, 'uVibrance'), preset.vibrance);
  gl.uniform1f(gl.getUniformLocation(program, 'uShadowLift'), preset.shadowLift);

  gl.drawArrays(gl.TRIANGLE_STRIP, 0, 4);
  gl.finish();

  const outCanvas = document.createElement('canvas');
  outCanvas.width = w;
  outCanvas.height = h;
  outCanvas.getContext('2d').drawImage(glCanvas, 0, 0);

  gl.deleteTexture(tex);
  gl.deleteBuffer(vbo);
  gl.deleteProgram(program);
  gl.deleteShader(vs);
  gl.deleteShader(fs);
  const loseCtx = gl.getExtension('WEBGL_lose_context');
  if (loseCtx) loseCtx.loseContext();
  glCanvas.width = 0;
  glCanvas.height = 0;

  return outCanvas;
}

function softCompressHighlight(v) {
  if (v <= 0.85) return Math.max(0, v);
  const over = v - 0.85;
  return Math.min(1, 0.85 + (0.145 * over) / (0.145 + over));
}

/**
 * Pure Canvas2D CPU fallback if WebGL is unavailable on the device.
 */
function runCanvas2DFallback(sourceCanvas, preset, stats) {
  const w = sourceCanvas.width;
  const h = sourceCanvas.height;
  const outCanvas = document.createElement('canvas');
  outCanvas.width = w;
  outCanvas.height = h;
  const ctx = outCanvas.getContext('2d', { willReadFrequently: true });
  ctx.drawImage(sourceCanvas, 0, 0);

  const imgData = ctx.getImageData(0, 0, w, h);
  const src = new Uint8ClampedArray(imgData.data);
  const dst = imgData.data;

  const invRange = 1 / Math.max(0.65, stats.whitePt - stats.blackPt);
  const rawGR = 1 + (stats.wbGain[0] - 1) * preset.wbStrength;
  const rawGG = 1 + (stats.wbGain[1] - 1) * preset.wbStrength;
  const rawGB = 1 + (stats.wbGain[2] - 1) * preset.wbStrength;
  const wbNorm = Math.max(0.85, 0.2126 * rawGR + 0.7152 * rawGG + 0.0722 * rawGB);
  const gR = rawGR / wbNorm;
  const gG = rawGG / wbNorm;
  const gB = rawGB / wbNorm;
  const lvlStr = preset.levelsStrength;

  for (let y = 0; y < h; y++) {
    const yPrev = Math.max(0, y - 1) * w;
    const yCurr = y * w;
    const yNext = Math.min(h - 1, y + 1) * w;

    for (let x = 0; x < w; x++) {
      const xPrev = Math.max(0, x - 1);
      const xNext = Math.min(w - 1, x + 1);
      const idx = (yCurr + x) * 4;

      const iL = (yCurr + xPrev) * 4;
      const iR = (yCurr + xNext) * 4;
      const iT = (yPrev + x) * 4;
      const iB = (yNext + x) * 4;

      let r = src[idx] / 255;
      let g = src[idx + 1] / 255;
      let b = src[idx + 2] / 255;
      const origLuma = 0.2126 * r + 0.7152 * g + 0.0722 * b;

      const avgR = (src[iL] + src[iR] + src[iT] + src[iB]) / 1020;
      const avgG = (src[iL + 1] + src[iR + 1] + src[iT + 1] + src[iB + 1]) / 1020;
      const avgB = (src[iL + 2] + src[iR + 2] + src[iT + 2] + src[iB + 2]) / 1020;

      r = r + (avgR - r) * (preset.denoiseStrength * 0.32);
      g = g + (avgG - g) * (preset.denoiseStrength * 0.32);
      b = b + (avgB - b) * (preset.denoiseStrength * 0.32);

      const hiDamp = Math.max(0, Math.min(1, 1 - (origLuma - 0.74) / 0.21));
      const dR = Math.max(-0.1, Math.min(0.1, r - avgR));
      const dG = Math.max(-0.1, Math.min(0.1, g - avgG));
      const dB = Math.max(-0.1, Math.min(0.1, b - avgB));

      r = Math.max(0, Math.min(1, r + (dR > 0 ? dR * hiDamp : dR) * preset.sharpenAmount * 0.65));
      g = Math.max(0, Math.min(1, g + (dG > 0 ? dG * hiDamp : dG) * preset.sharpenAmount * 0.65));
      b = Math.max(0, Math.min(1, b + (dB > 0 ? dB * hiDamp : dB) * preset.sharpenAmount * 0.65));

      // Gentle WB + blended levels + balanced contrast + soft highlight compression
      r *= gR;
      g *= gG;
      b *= gB;

      r = r * (1 - lvlStr) + Math.max(0, Math.min(1, (r - stats.blackPt) * invRange)) * lvlStr;
      g = g * (1 - lvlStr) + Math.max(0, Math.min(1, (g - stats.blackPt) * invRange)) * lvlStr;
      b = b * (1 - lvlStr) + Math.max(0, Math.min(1, (b - stats.blackPt) * invRange)) * lvlStr;

      r = (r - 0.5) * preset.contrastBoost + 0.5;
      g = (g - 0.5) * preset.contrastBoost + 0.5;
      b = (b - 0.5) * preset.contrastBoost + 0.5;

      dst[idx] = Math.round(softCompressHighlight(r) * 255);
      dst[idx + 1] = Math.round(softCompressHighlight(g) * 255);
      dst[idx + 2] = Math.round(softCompressHighlight(b) * 255);
      dst[idx + 3] = 255;
    }
  }

  ctx.putImageData(imgData, 0, 0);
  return outCanvas;
}

/**
 * Public entry point: Instant Auto Color, Denoise & Sharpen (<1s offline).
 */
export function runInstantColorEnhance(sourceCanvas, presetKey = 'studio') {
  const preset = COLOR_PRESETS[presetKey] || COLOR_PRESETS.studio;
  const stats = analyzeImageStats(sourceCanvas);

  try {
    const webglResult = runWebGLFilter(sourceCanvas, preset, stats);
    if (webglResult) {
      return { canvas: webglResult, engine: 'Instant Studio' };
    }
  } catch (err) {
    console.warn('[Clarix] Color filter fallback:', err);
  }

  const cpuResult = runCanvas2DFallback(sourceCanvas, preset, stats);
  return { canvas: cpuResult, engine: 'Instant Studio' };
}

// ============================================================================
// Fast High-Quality 2x Lanczos-3 / Bicubic Upscaler (<20ms GPU)
// ============================================================================

const LANCZOS2X_FRAG_SHADER = `
  precision highp float;
  uniform sampler2D uTex;
  uniform vec2 uSrcSize;
  uniform vec2 uSrcTexel;
  varying vec2 vUv;

  float lanczos3(float x) {
    float ax = abs(x);
    if (ax < 0.0001) return 1.0;
    if (ax >= 3.0) return 0.0;
    float px = 3.14159265359 * ax;
    return (sin(px) * sin(px / 3.0)) / ((px * px) / 3.0);
  }

  void main() {
    vec2 srcCoord = vUv * uSrcSize - vec2(0.5);
    vec2 baseIdx = floor(srcCoord);
    vec2 frac = srcCoord - baseIdx;

    vec3 sum = vec3(0.0);
    float wSum = 0.0;
    vec3 localMin = vec3(1.0);
    vec3 localMax = vec3(0.0);

    for (int dy = -2; dy <= 3; dy++) {
      float wy = lanczos3(float(dy) - frac.y);
      float sy = clamp((baseIdx.y + float(dy) + 0.5) * uSrcTexel.y, 0.0, 1.0);
      for (int dx = -2; dx <= 3; dx++) {
        float wx = lanczos3(float(dx) - frac.x);
        float w = wx * wy;
        float sx = clamp((baseIdx.x + float(dx) + 0.5) * uSrcTexel.x, 0.0, 1.0);
        vec3 s = texture2D(uTex, vec2(sx, sy)).rgb;
        sum += s * w;
        wSum += w;
        if (dx >= 0 && dx <= 1 && dy >= 0 && dy <= 1) {
          localMin = min(localMin, s);
          localMax = max(localMax, s);
        }
      }
    }

    vec3 col = sum / max(wSum, 0.0001);
    // Soft ringing-guard clamp keeps crisp Lanczos edges without overshoot halos
    col = clamp(col, localMin - vec3(0.04), localMax + vec3(0.04));
    gl_FragColor = vec4(clamp(col, 0.0, 1.0), 1.0);
  }
`;

export function upscaleCanvasLanczos2x(sourceCanvas) {
  const srcW = sourceCanvas.width;
  const srcH = sourceCanvas.height;
  const dstW = srcW * 2;
  const dstH = srcH * 2;

  try {
    const glCanvas = document.createElement('canvas');
    glCanvas.width = dstW;
    glCanvas.height = dstH;

    const gl = glCanvas.getContext('webgl', {
      preserveDrawingBuffer: true,
      premultipliedAlpha: false,
      antialias: false
    });

    if (gl) {
      const vs = compileShader(gl, gl.VERTEX_SHADER, VERT_SHADER);
      const fs = compileShader(gl, gl.FRAGMENT_SHADER, LANCZOS2X_FRAG_SHADER);
      const program = gl.createProgram();
      gl.attachShader(program, vs);
      gl.attachShader(program, fs);
      gl.linkProgram(program);

      if (gl.getProgramParameter(program, gl.LINK_STATUS)) {
        gl.useProgram(program);
        gl.viewport(0, 0, dstW, dstH);

        const quad = new Float32Array([-1, -1, 1, -1, -1, 1, 1, 1]);
        const vbo = gl.createBuffer();
        gl.bindBuffer(gl.ARRAY_BUFFER, vbo);
        gl.bufferData(gl.ARRAY_BUFFER, quad, gl.STATIC_DRAW);

        const aPos = gl.getAttribLocation(program, 'aPos');
        gl.enableVertexAttribArray(aPos);
        gl.vertexAttribPointer(aPos, 2, gl.FLOAT, false, 0, 0);

        const tex = gl.createTexture();
        gl.bindTexture(gl.TEXTURE_2D, tex);
        gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
        gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
        gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.NEAREST);
        gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.NEAREST);
        gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA, gl.RGBA, gl.UNSIGNED_BYTE, sourceCanvas);

        gl.uniform1i(gl.getUniformLocation(program, 'uTex'), 0);
        gl.uniform2f(gl.getUniformLocation(program, 'uSrcSize'), srcW, srcH);
        gl.uniform2f(gl.getUniformLocation(program, 'uSrcTexel'), 1.0 / srcW, 1.0 / srcH);

        gl.drawArrays(gl.TRIANGLE_STRIP, 0, 4);
        gl.finish();

        const outCanvas = document.createElement('canvas');
        outCanvas.width = dstW;
        outCanvas.height = dstH;
        outCanvas.getContext('2d').drawImage(glCanvas, 0, 0);

        gl.deleteTexture(tex);
        gl.deleteBuffer(vbo);
        gl.deleteProgram(program);
        gl.deleteShader(vs);
        gl.deleteShader(fs);
        const loseCtx = gl.getExtension('WEBGL_lose_context');
        if (loseCtx) loseCtx.loseContext();
        glCanvas.width = 0;
        glCanvas.height = 0;
        return outCanvas;
      }
      gl.deleteProgram(program);
      gl.deleteShader(vs);
      gl.deleteShader(fs);
    }
    glCanvas.width = 0;
    glCanvas.height = 0;
  } catch (err) {
    console.warn('[Clarix] Lanczos2x GPU fallback to bicubic Canvas2D:', err);
  }

  // High-quality Canvas2D bicubic fallback
  const outCanvas = document.createElement('canvas');
  outCanvas.width = dstW;
  outCanvas.height = dstH;
  const ctx = outCanvas.getContext('2d');
  ctx.imageSmoothingEnabled = true;
  ctx.imageSmoothingQuality = 'high';
  ctx.drawImage(sourceCanvas, 0, 0, dstW, dstH);
  return outCanvas;
}

// ============================================================================
// Smart HD 3-Scale Iterative Deconvolution & Local Clarity + Dark Selfie Recovery
// ============================================================================

const CLARITY_VERT_SHADER = `
  attribute vec2 aPos;
  uniform float uFlipY;
  varying vec2 vUv;
  void main() {
    vec2 uv = aPos * 0.5 + 0.5;
    vUv = vec2(uv.x, mix(uv.y, 1.0 - uv.y, uFlipY));
    gl_Position = vec4(aPos, 0.0, 1.0);
  }
`;

const CLARITY_FRAG_SHADER = `
  precision highp float;
  uniform sampler2D uTex;
  uniform vec2 uTexel;
  uniform float uIter;
  uniform float uApplyTone;
  uniform float uAutoLift;
  uniform vec4 uFace0; // (cx, cy, rx, ry) in UV space; rx <= 0 means unused
  uniform vec4 uFace1;
  uniform vec4 uFace2;
  varying vec2 vUv;

  float luma(vec3 c) {
    return dot(c, vec3(0.2126, 0.7152, 0.0722));
  }

  float faceEllipseMask(vec2 uv, vec4 box) {
    if (box.z <= 0.0001 || box.w <= 0.0001) return 0.0;
    vec2 d = (uv - box.xy) / box.zw;
    float r = length(d);
    // Smooth wide feather so restored face blends cohesively into chin, neck, suit & tie
    return 1.0 - smoothstep(0.42, 1.32, r);
  }

  vec3 compressHighlights(vec3 c) {
    const float knee = 0.85;
    const float headroom = 0.145;
    vec3 over = max(c - vec3(knee), vec3(0.0));
    vec3 rolled = vec3(knee) + (headroom * over) / (headroom + over);
    return mix(c, rolled, step(vec3(knee), c));
  }

  vec3 sampleRingBlur(vec2 uv, vec2 radiusPx) {
    vec2 r = uTexel * radiusPx;
    vec2 rd = r * 0.7071;
    vec3 c = texture2D(uTex, uv).rgb * 2.4;
    c += texture2D(uTex, clamp(uv + vec2(-r.x, 0.0), 0.0, 1.0)).rgb;
    c += texture2D(uTex, clamp(uv + vec2( r.x, 0.0), 0.0, 1.0)).rgb;
    c += texture2D(uTex, clamp(uv + vec2(0.0, -r.y), 0.0, 1.0)).rgb;
    c += texture2D(uTex, clamp(uv + vec2(0.0,  r.y), 0.0, 1.0)).rgb;
    c += texture2D(uTex, clamp(uv + vec2(-rd.x, -rd.y), 0.0, 1.0)).rgb * 0.85;
    c += texture2D(uTex, clamp(uv + vec2( rd.x, -rd.y), 0.0, 1.0)).rgb * 0.85;
    c += texture2D(uTex, clamp(uv + vec2(-rd.x,  rd.y), 0.0, 1.0)).rgb * 0.85;
    c += texture2D(uTex, clamp(uv + vec2( rd.x,  rd.y), 0.0, 1.0)).rgb * 0.85;
    return c / 9.8;
  }

  void main() {
    vec3 center = texture2D(uTex, vUv).rgb;
    float cLuma = luma(center);

    // 1. Smooth face-to-clothing blend mask
    float fMask = max(
      faceEllipseMask(vUv, uFace0),
      max(faceEllipseMask(vUv, uFace1), faceEllipseMask(vUv, uFace2))
    );

    // 2. Multi-scale gradient detector (catches both crisp edges AND soft out-of-focus suit/tie/collar contours)
    float tl1 = luma(texture2D(uTex, clamp(vUv + vec2(-1.0, -1.0) * uTexel, 0.0, 1.0)).rgb);
    float tc1 = luma(texture2D(uTex, clamp(vUv + vec2( 0.0, -1.0) * uTexel, 0.0, 1.0)).rgb);
    float tr1 = luma(texture2D(uTex, clamp(vUv + vec2( 1.0, -1.0) * uTexel, 0.0, 1.0)).rgb);
    float ml1 = luma(texture2D(uTex, clamp(vUv + vec2(-1.0,  0.0) * uTexel, 0.0, 1.0)).rgb);
    float mr1 = luma(texture2D(uTex, clamp(vUv + vec2( 1.0,  0.0) * uTexel, 0.0, 1.0)).rgb);
    float bl1 = luma(texture2D(uTex, clamp(vUv + vec2(-1.0,  1.0) * uTexel, 0.0, 1.0)).rgb);
    float bc1 = luma(texture2D(uTex, clamp(vUv + vec2( 0.0,  1.0) * uTexel, 0.0, 1.0)).rgb);
    float br1 = luma(texture2D(uTex, clamp(vUv + vec2( 1.0,  1.0) * uTexel, 0.0, 1.0)).rgb);
    float gx1 = -tl1 - 2.0 * ml1 - bl1 + tr1 + 2.0 * mr1 + br1;
    float gy1 = -tl1 - 2.0 * tc1 - tr1 + bl1 + 2.0 * bc1 + br1;
    float grad1 = sqrt(gx1 * gx1 + gy1 * gy1);

    // 2.5px wider Sobel detects soft blurred clothing folds, tie, lapels & mid-ground subjects
    vec2 t2 = uTexel * 2.5;
    float ml2 = luma(texture2D(uTex, clamp(vUv + vec2(-t2.x, 0.0), 0.0, 1.0)).rgb);
    float mr2 = luma(texture2D(uTex, clamp(vUv + vec2( t2.x, 0.0), 0.0, 1.0)).rgb);
    float tc2 = luma(texture2D(uTex, clamp(vUv + vec2(0.0, -t2.y), 0.0, 1.0)).rgb);
    float bc2 = luma(texture2D(uTex, clamp(vUv + vec2(0.0,  t2.y), 0.0, 1.0)).rgb);
    float grad2 = sqrt((mr2 - ml2) * (mr2 - ml2) + (bc2 - tc2) * (bc2 - tc2)) * 2.2;

    float grad = max(grad1, grad2);
    // Low threshold (0.015 -> 0.12) sharpens soft blurred clothing/objects while flat background bokeh (<0.015) stays noise-free
    float edgeMask = smoothstep(0.015, 0.12, grad);

    // 3. Three-scale iterative deconvolution & local clarity kernels (1.2px, 2.8px, 5.5px)
    vec3 blurFine  = sampleRingBlur(vUv, vec2(1.2, 1.2));
    vec3 blurMed   = sampleRingBlur(vUv, vec2(2.8, 2.8));
    vec3 blurBroad = sampleRingBlur(vUv, vec2(5.5, 5.5));

    vec3 dFine  = clamp(center - blurFine,  vec3(-0.15), vec3(0.15));
    vec3 dMed   = clamp(center - blurMed,   vec3(-0.13), vec3(0.13));
    vec3 dBroad = clamp(center - blurBroad, vec3(-0.10), vec3(0.10));

    float hiDamp = 1.0 - smoothstep(0.75, 0.96, cLuma);
    float nonFaceGain = mix(1.0, mix(0.52, 0.44, uIter), fMask);
    float iterScale = mix(1.0, 0.72, uIter);

    float wFine  = 1.15 * edgeMask * nonFaceGain * iterScale;
    float wMed   = 0.72 * (0.22 + 0.78 * edgeMask) * nonFaceGain * iterScale;
    float wBroad = 0.44 * (0.28 + 0.72 * edgeMask) * nonFaceGain * iterScale;

    vec3 deconv =
      (max(dFine,  vec3(0.0)) * hiDamp + min(dFine,  vec3(0.0))) * wFine +
      (max(dMed,   vec3(0.0)) * hiDamp + min(dMed,   vec3(0.0))) * wMed +
      (max(dBroad, vec3(0.0)) * hiDamp + min(dBroad, vec3(0.0))) * wBroad;

    vec3 col = clamp(center + deconv, 0.0, 1.0);

    // 4. Final-pass Dark Selfie Tone Recovery + Soft Highlight Compression
    if (uApplyTone > 0.5) {
      if (uAutoLift > 0.005) {
        float y = max(0.0005, luma(col));
        float gammaExp = 1.0 - uAutoLift * 0.34;
        float liftedY = pow(y, gammaExp);
        float shadowBoost = pow(clamp(1.0 - y * 1.15, 0.0, 1.0), 1.9) * uAutoLift * 0.22;
        float targetY = min(0.96, liftedY + shadowBoost);
        float lumaScale = clamp(targetY / y, 1.0, 2.15);
        col = col * lumaScale;

        float avg = (col.r + col.g + col.b) / 3.0;
        col = mix(vec3(avg), col, 1.0 + uAutoLift * 0.08);
      }
      col = clamp(compressHighlights(max(col, vec3(0.0))), 0.0, 1.0);
    }

    gl_FragColor = vec4(col, 1.0);
  }
`;

/**
 * Measure average luminance across the whole frame and inside detected face box(es)
 * to compute automatic low-light / dark selfie recovery strength.
 */
function computeDarkSelfieLift(canvas, faceBoxes = []) {
  const w = canvas.width;
  const h = canvas.height;
  const thumb = document.createElement('canvas');
  const maxDim = 128;
  const scale = Math.min(1, maxDim / Math.max(w, h));
  const sw = Math.max(8, Math.round(w * scale));
  const sh = Math.max(8, Math.round(h * scale));
  thumb.width = sw;
  thumb.height = sh;
  const ctx = thumb.getContext('2d', { willReadFrequently: true });
  ctx.drawImage(canvas, 0, 0, sw, sh);
  const data = ctx.getImageData(0, 0, sw, sh).data;
  thumb.width = 0;
  thumb.height = 0;

  let totalLum = 0;
  const totalPx = sw * sh;
  for (let i = 0; i < data.length; i += 4) {
    totalLum += (0.2126 * data[i] + 0.7152 * data[i + 1] + 0.0722 * data[i + 2]) / 255;
  }
  const avgLum = totalLum / Math.max(1, totalPx);

  let faceLum = avgLum;
  if (faceBoxes.length > 0) {
    let fSum = 0;
    let fCount = 0;
    for (const box of faceBoxes) {
      const x0 = Math.max(0, Math.floor((box.x + box.size * 0.25) * scale));
      const y0 = Math.max(0, Math.floor((box.y + box.size * 0.16) * scale));
      const x1 = Math.min(sw, Math.ceil((box.x + box.size * 0.75) * scale));
      const y1 = Math.min(sh, Math.ceil((box.y + box.size * 0.65) * scale));
      for (let y = y0; y < y1; y++) {
        for (let x = x0; x < x1; x++) {
          const p = (y * sw + x) * 4;
          fSum += (0.2126 * data[p] + 0.7152 * data[p + 1] + 0.0722 * data[p + 2]) / 255;
          fCount++;
        }
      }
    }
    if (fCount > 10) faceLum = fSum / fCount;
  }

  const subjectLum = faceBoxes.length > 0 ? Math.min(avgLum, faceLum) : avgLum;
  if (subjectLum >= 0.42) {
    return { autoLift: 0, subjectLum, wasBrightened: false };
  }

  const autoLift = Math.max(0, Math.min(1, (0.42 - subjectLum) / 0.28));
  return { autoLift, subjectLum, wasBrightened: autoLift > 0.06 };
}

function packFaceUniform(box, width, height) {
  if (!box || width <= 0 || height <= 0) return [0, 0, 0, 0];
  // Calibrated to the 1.95x +22% downward crop: face sits at y ~ 0.39 of crop height
  const cx = (box.x + box.size * 0.50) / width;
  const cy = (box.y + box.size * 0.39) / height;
  const rx = (box.size * 0.22) / width;
  const ry = (box.size * 0.25) / height;
  return [cx, cy, rx, ry];
}

function runClarityWebGL(sourceCanvas, faceBoxes, autoLift) {
  const w = sourceCanvas.width;
  const h = sourceCanvas.height;

  const glCanvas = document.createElement('canvas');
  glCanvas.width = w;
  glCanvas.height = h;

  const gl = glCanvas.getContext('webgl', {
    preserveDrawingBuffer: true,
    premultipliedAlpha: false,
    antialias: false
  });
  if (!gl) return null;

  const vs = compileShader(gl, gl.VERTEX_SHADER, CLARITY_VERT_SHADER);
  const fs = compileShader(gl, gl.FRAGMENT_SHADER, CLARITY_FRAG_SHADER);
  const program = gl.createProgram();
  gl.attachShader(program, vs);
  gl.attachShader(program, fs);
  gl.linkProgram(program);

  if (!gl.getProgramParameter(program, gl.LINK_STATUS)) {
    gl.deleteProgram(program);
    gl.deleteShader(vs);
    gl.deleteShader(fs);
    return null;
  }

  const createTex = () => {
    const t = gl.createTexture();
    gl.bindTexture(gl.TEXTURE_2D, t);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.LINEAR);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.LINEAR);
    return t;
  };

  const tex0 = createTex();
  gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA, gl.RGBA, gl.UNSIGNED_BYTE, sourceCanvas);

  const texA = createTex();
  gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA, w, h, 0, gl.RGBA, gl.UNSIGNED_BYTE, null);

  const fbo = gl.createFramebuffer();
  gl.bindFramebuffer(gl.FRAMEBUFFER, fbo);
  gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0, gl.TEXTURE_2D, texA, 0);

  if (gl.checkFramebufferStatus(gl.FRAMEBUFFER) !== gl.FRAMEBUFFER_COMPLETE) {
    gl.bindFramebuffer(gl.FRAMEBUFFER, null);
    gl.deleteFramebuffer(fbo);
    gl.deleteTexture(tex0);
    gl.deleteTexture(texA);
    gl.deleteProgram(program);
    gl.deleteShader(vs);
    gl.deleteShader(fs);
    return null;
  }

  gl.useProgram(program);
  gl.viewport(0, 0, w, h);

  const quad = new Float32Array([-1, -1, 1, -1, -1, 1, 1, 1]);
  const vbo = gl.createBuffer();
  gl.bindBuffer(gl.ARRAY_BUFFER, vbo);
  gl.bufferData(gl.ARRAY_BUFFER, quad, gl.STATIC_DRAW);

  const aPos = gl.getAttribLocation(program, 'aPos');
  gl.enableVertexAttribArray(aPos);
  gl.vertexAttribPointer(aPos, 2, gl.FLOAT, false, 0, 0);

  gl.uniform1i(gl.getUniformLocation(program, 'uTex'), 0);
  gl.uniform2f(gl.getUniformLocation(program, 'uTexel'), 1.0 / w, 1.0 / h);
  gl.uniform1f(gl.getUniformLocation(program, 'uAutoLift'), autoLift);
  gl.uniform4fv(gl.getUniformLocation(program, 'uFace0'), new Float32Array(packFaceUniform(faceBoxes[0], w, h)));
  gl.uniform4fv(gl.getUniformLocation(program, 'uFace1'), new Float32Array(packFaceUniform(faceBoxes[1], w, h)));
  gl.uniform4fv(gl.getUniformLocation(program, 'uFace2'), new Float32Array(packFaceUniform(faceBoxes[2], w, h)));

  // Iteration 1: sourceCanvas (tex0) -> ping-pong FBO (texA)
  gl.activeTexture(gl.TEXTURE0);
  gl.bindTexture(gl.TEXTURE_2D, tex0);
  gl.bindFramebuffer(gl.FRAMEBUFFER, fbo);
  gl.uniform1f(gl.getUniformLocation(program, 'uFlipY'), 0.0);
  gl.uniform1f(gl.getUniformLocation(program, 'uIter'), 0.0);
  gl.uniform1f(gl.getUniformLocation(program, 'uApplyTone'), 0.0);
  gl.drawArrays(gl.TRIANGLE_STRIP, 0, 4);

  // Iteration 2: texA -> default framebuffer + local clarity + dark selfie tone recovery
  gl.bindTexture(gl.TEXTURE_2D, texA);
  gl.bindFramebuffer(gl.FRAMEBUFFER, null);
  gl.uniform1f(gl.getUniformLocation(program, 'uFlipY'), 1.0);
  gl.uniform1f(gl.getUniformLocation(program, 'uIter'), 1.0);
  gl.uniform1f(gl.getUniformLocation(program, 'uApplyTone'), 1.0);
  gl.drawArrays(gl.TRIANGLE_STRIP, 0, 4);
  gl.finish();

  const outCanvas = document.createElement('canvas');
  outCanvas.width = w;
  outCanvas.height = h;
  outCanvas.getContext('2d').drawImage(glCanvas, 0, 0);

  gl.deleteFramebuffer(fbo);
  gl.deleteTexture(tex0);
  gl.deleteTexture(texA);
  gl.deleteBuffer(vbo);
  gl.deleteProgram(program);
  gl.deleteShader(vs);
  gl.deleteShader(fs);
  const loseCtx = gl.getExtension('WEBGL_lose_context');
  if (loseCtx) loseCtx.loseContext();
  glCanvas.width = 0;
  glCanvas.height = 0;

  return outCanvas;
}

function runClarityCanvas2DFallback(sourceCanvas, faceBoxes, autoLift) {
  const w = sourceCanvas.width;
  const h = sourceCanvas.height;
  const outCanvas = document.createElement('canvas');
  outCanvas.width = w;
  outCanvas.height = h;
  const ctx = outCanvas.getContext('2d', { willReadFrequently: true });
  ctx.drawImage(sourceCanvas, 0, 0);

  const imgData = ctx.getImageData(0, 0, w, h);
  let src = new Uint8ClampedArray(imgData.data);
  const dst = imgData.data;

  const packedFaces = faceBoxes.slice(0, 3).map((b) => ({
    cx: b.x + b.size * 0.50,
    cy: b.y + b.size * 0.39,
    rx: Math.max(1, b.size * 0.22),
    ry: Math.max(1, b.size * 0.25)
  }));

  const gammaExp = 1.0 - autoLift * 0.34;
  const clampD = (v, lim) => Math.max(-lim, Math.min(lim, v));

  for (let iter = 0; iter < 2; iter++) {
    const iterScale = iter === 0 ? 1.0 : 0.72;
    const faceFloor = iter === 0 ? 0.52 : 0.44;
    const applyTone = iter === 1;

    for (let y = 0; y < h; y++) {
      const yCurr = y * w;
      const y1T = Math.max(0, y - 1) * w;
      const y1B = Math.min(h - 1, y + 1) * w;
      const y3T = Math.max(0, y - 3) * w;
      const y3B = Math.min(h - 1, y + 3) * w;
      const y5T = Math.max(0, y - 5) * w;
      const y5B = Math.min(h - 1, y + 5) * w;

      for (let x = 0; x < w; x++) {
        const idx = (yCurr + x) * 4;
        const x1L = Math.max(0, x - 1), x1R = Math.min(w - 1, x + 1);
        const x3L = Math.max(0, x - 3), x3R = Math.min(w - 1, x + 3);
        const x5L = Math.max(0, x - 5), x5R = Math.min(w - 1, x + 5);

        let fMask = 0;
        for (const fb of packedFaces) {
          const dist = Math.hypot((x - fb.cx) / fb.rx, (y - fb.cy) / fb.ry);
          if (dist < 1.32) {
            const t = Math.max(0, Math.min(1, (dist - 0.42) / 0.90));
            const m = 1.0 - t * t * (3.0 - 2.0 * t);
            if (m > fMask) fMask = m;
          }
        }

        const r = src[idx] / 255;
        const g = src[idx + 1] / 255;
        const b = src[idx + 2] / 255;
        const cLuma = 0.2126 * r + 0.7152 * g + 0.0722 * b;

        const i1L = (yCurr + x1L) * 4, i1R = (yCurr + x1R) * 4;
        const i1T = (y1T + x) * 4, i1B = (y1B + x) * 4;
        const lum1L = (0.2126 * src[i1L] + 0.7152 * src[i1L + 1] + 0.0722 * src[i1L + 2]) / 255;
        const lum1R = (0.2126 * src[i1R] + 0.7152 * src[i1R + 1] + 0.0722 * src[i1R + 2]) / 255;
        const lum1T = (0.2126 * src[i1T] + 0.7152 * src[i1T + 1] + 0.0722 * src[i1T + 2]) / 255;
        const lum1B = (0.2126 * src[i1B] + 0.7152 * src[i1B + 1] + 0.0722 * src[i1B + 2]) / 255;

        const i3L = (yCurr + x3L) * 4, i3R = (yCurr + x3R) * 4;
        const i3T = (y3T + x) * 4, i3B = (y3B + x) * 4;
        const lum3L = (0.2126 * src[i3L] + 0.7152 * src[i3L + 1] + 0.0722 * src[i3L + 2]) / 255;
        const lum3R = (0.2126 * src[i3R] + 0.7152 * src[i3R + 1] + 0.0722 * src[i3R + 2]) / 255;
        const lum3T = (0.2126 * src[i3T] + 0.7152 * src[i3T + 1] + 0.0722 * src[i3T + 2]) / 255;
        const lum3B = (0.2126 * src[i3B] + 0.7152 * src[i3B + 1] + 0.0722 * src[i3B + 2]) / 255;

        const grad = Math.max(
          Math.hypot(lum1R - lum1L, lum1B - lum1T) * 2.0,
          Math.hypot(lum3R - lum3L, lum3B - lum3T) * 2.2
        );
        const gt = Math.max(0, Math.min(1, (grad - 0.015) / 0.105));
        const edgeMask = gt * gt * (3.0 - 2.0 * gt);

        const fineR = (src[i1L] + src[i1R] + src[i1T] + src[i1B]) / 1020;
        const fineG = (src[i1L + 1] + src[i1R + 1] + src[i1T + 1] + src[i1B + 1]) / 1020;
        const fineB = (src[i1L + 2] + src[i1R + 2] + src[i1T + 2] + src[i1B + 2]) / 1020;

        const medR = (src[i3L] + src[i3R] + src[i3T] + src[i3B]) / 1020;
        const medG = (src[i3L + 1] + src[i3R + 1] + src[i3T + 1] + src[i3B + 1]) / 1020;
        const medB = (src[i3L + 2] + src[i3R + 2] + src[i3T + 2] + src[i3B + 2]) / 1020;

        const i5L = (yCurr + x5L) * 4, i5R = (yCurr + x5R) * 4;
        const i5T = (y5T + x) * 4, i5B = (y5B + x) * 4;
        const brdR = (src[i5L] + src[i5R] + src[i5T] + src[i5B]) / 1020;
        const brdG = (src[i5L + 1] + src[i5R + 1] + src[i5T + 1] + src[i5B + 1]) / 1020;
        const brdB = (src[i5L + 2] + src[i5R + 2] + src[i5T + 2] + src[i5B + 2]) / 1020;

        const nonFaceGain = 1.0 - fMask * (1.0 - faceFloor);
        const hiDamp = Math.max(0, Math.min(1, 1 - (cLuma - 0.75) / 0.21));

        const wFine = 1.10 * edgeMask * nonFaceGain * iterScale;
        const wMed = 0.68 * (0.22 + 0.78 * edgeMask) * nonFaceGain * iterScale;
        const wBrd = 0.42 * (0.28 + 0.72 * edgeMask) * nonFaceGain * iterScale;

        const applyD = (d, amt) => (d > 0 ? d * hiDamp : d) * amt;
        let outR = Math.max(0, Math.min(1, r + applyD(clampD(r - fineR, 0.15), wFine) + applyD(clampD(r - medR, 0.13), wMed) + applyD(clampD(r - brdR, 0.10), wBrd)));
        let outG = Math.max(0, Math.min(1, g + applyD(clampD(g - fineG, 0.15), wFine) + applyD(clampD(g - medG, 0.13), wMed) + applyD(clampD(g - brdG, 0.10), wBrd)));
        let outB = Math.max(0, Math.min(1, b + applyD(clampD(b - fineB, 0.15), wFine) + applyD(clampD(b - medB, 0.13), wMed) + applyD(clampD(b - brdB, 0.10), wBrd)));

        if (applyTone && autoLift > 0.005) {
          const yVal = Math.max(0.0005, 0.2126 * outR + 0.7152 * outG + 0.0722 * outB);
          const lifted = Math.pow(yVal, gammaExp) + Math.pow(Math.max(0, 1 - yVal * 1.15), 1.9) * autoLift * 0.22;
          const sc = Math.max(1, Math.min(2.15, Math.min(0.96, lifted) / yVal));
          outR *= sc;
          outG *= sc;
          outB *= sc;
        }

        if (applyTone) {
          dst[idx] = Math.round(softCompressHighlight(outR) * 255);
          dst[idx + 1] = Math.round(softCompressHighlight(outG) * 255);
          dst[idx + 2] = Math.round(softCompressHighlight(outB) * 255);
        } else {
          dst[idx] = Math.round(outR * 255);
          dst[idx + 1] = Math.round(outG * 255);
          dst[idx + 2] = Math.round(outB * 255);
        }
        dst[idx + 3] = 255;
      }
    }

    if (iter === 0) {
      src = new Uint8ClampedArray(dst);
    }
  }

  ctx.putImageData(imgData, 0, 0);
  return outCanvas;
}

/**
 * Full-frame 3-Scale Iterative Deconvolution & Local Clarity + Dark Selfie Tone Recovery.
 * Reconstructs crisp details across soft/out-of-focus clothing (suit lapels, ties, collars,
 * hair & objects), keeps flat bokeh noise-free, blends seamlessly with restored faces,
 * and brightens dark selfies (<0.42 luma) without blowing out highlights.
 */
export function applySmartFrameClarityAndTone(sourceCanvas, { faceBoxes = [] } = {}) {
  const toneStats = computeDarkSelfieLift(sourceCanvas, faceBoxes);

  try {
    const glOut = runClarityWebGL(sourceCanvas, faceBoxes, toneStats.autoLift);
    if (glOut) {
      return { canvas: glOut, ...toneStats };
    }
  } catch (err) {
    console.warn('[Clarix] Smart clarity fallback:', err);
  }

  const cpuOut = runClarityCanvas2DFallback(sourceCanvas, faceBoxes, toneStats.autoLift);
  return { canvas: cpuOut, ...toneStats };
}
