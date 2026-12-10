/**
 * Clarix Instant Filter Engine — <1s Offline WebGL Auto Color, Bilateral Denoise & Sharpen
 * Runs 100% offline on GPU via WebGL fragment shader with automatic Canvas2D CPU fallback.
 */

export const COLOR_PRESETS = {
  studio: {
    label: 'Auto Studio',
    denoiseStrength: 0.42,
    sharpenAmount: 0.68,
    contrastBoost: 1.12,
    vibrance: 0.22,
    shadowLift: 0.14,
    wbStrength: 0.55
  },
  vivid: {
    label: 'Vivid Pop',
    denoiseStrength: 0.32,
    sharpenAmount: 0.78,
    contrastBoost: 1.18,
    vibrance: 0.42,
    shadowLift: 0.16,
    wbStrength: 0.65
  },
  denoise: {
    label: 'Night Denoise',
    denoiseStrength: 0.85,
    sharpenAmount: 0.45,
    contrastBoost: 1.09,
    vibrance: 0.18,
    shadowLift: 0.28,
    wbStrength: 0.45
  },
  crisp: {
    label: 'Crisp Detail',
    denoiseStrength: 0.25,
    sharpenAmount: 1.05,
    contrastBoost: 1.15,
    vibrance: 0.16,
    shadowLift: 0.08,
    wbStrength: 0.5
  }
};

/**
 * Analyze image histogram/channels on a fast 128px thumbnail for auto white balance & levels.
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

  // Find 1.5% black point and 98.5% white point for gentle auto-levels
  const lowTarget = n * 0.015;
  const highTarget = n * 0.985;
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

  // Clamp auto-levels so dark moody photos aren't washed out
  const blackNorm = Math.min(0.18, blackPt / 255);
  const whiteNorm = Math.max(0.76, whitePt / 255);

  const avgR = Math.max(1, sumR / n);
  const avgG = Math.max(1, sumG / n);
  const avgB = Math.max(1, sumB / n);
  const gray = (avgR + avgG + avgB) / 3;

  // Bounded gray-world white balance gains
  const clampGain = (v) => Math.max(0.86, Math.min(1.16, v));
  return {
    blackPt: blackNorm,
    whitePt: Math.max(blackNorm + 0.45, whiteNorm),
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
  uniform float uDenoise;
  uniform float uSharpen;
  uniform float uContrast;
  uniform float uVibrance;
  uniform float uShadowLift;
  varying vec2 vUv;

  float luma(vec3 c) {
    return dot(c, vec3(0.2126, 0.7152, 0.0722));
  }

  void main() {
    vec3 center = texture2D(uTex, vUv).rgb;

    // 1. Edge-preserving 5x5 bilateral denoise + local blur for unsharp mask
    vec3 bilatSum = vec3(0.0);
    float bilatWeight = 0.0;
    vec3 blurSum = vec3(0.0);
    float blurWeight = 0.0;

    float rangeSigma = mix(0.04, 0.16, uDenoise);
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

    // 2. Detail-preserving Unsharp Mask (with soft halo clamp)
    vec3 detail = denoised - blurred;
    detail = clamp(detail, vec3(-0.18), vec3(0.18));
    vec3 col = clamp(denoised + detail * uSharpen, 0.0, 1.0);

    // 3. Auto White Balance
    vec3 wb = col * mix(vec3(1.0), uWbGain, uWbStrength);
    col = clamp(wb, 0.0, 1.0);

    // 4. Adaptive Levels stretch
    col = clamp((col - uBlackPt) / max(0.25, (uWhitePt - uBlackPt)), 0.0, 1.0);

    // 5. Shadow lift & smooth highlight rolloff
    float y = luma(col);
    float shadowMask = pow(1.0 - y, 2.2);
    col = clamp(col + col * shadowMask * uShadowLift * 1.45 + vec3(shadowMask * uShadowLift * 0.06), 0.0, 1.0);

    // 6. Filmic S-curve contrast around mid-gray
    col = clamp((col - 0.5) * uContrast + 0.5, 0.0, 1.0);

    // 7. Natural Vibrance (boosts muted colors more than already-saturated / skin tones)
    float maxC = max(col.r, max(col.g, col.b));
    float minC = min(col.r, min(col.g, col.b));
    float sat = maxC - minC;
    float avg = (col.r + col.g + col.b) / 3.0;
    float vibFactor = uVibrance * (1.0 - sat);
    col = clamp(mix(vec3(avg), col, 1.0 + vibFactor), 0.0, 1.0);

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
  gl.uniform1f(gl.getUniformLocation(program, 'uDenoise'), preset.denoiseStrength);
  gl.uniform1f(gl.getUniformLocation(program, 'uSharpen'), preset.sharpenAmount);
  gl.uniform1f(gl.getUniformLocation(program, 'uContrast'), preset.contrastBoost);
  gl.uniform1f(gl.getUniformLocation(program, 'uVibrance'), preset.vibrance);
  gl.uniform1f(gl.getUniformLocation(program, 'uShadowLift'), preset.shadowLift);

  gl.drawArrays(gl.TRIANGLE_STRIP, 0, 4);
  gl.finish();

  // Copy to clean 2D canvas and free WebGL context immediately to save GPU memory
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

  const invRange = 1 / Math.max(0.25, stats.whitePt - stats.blackPt);
  const gR = 1 + (stats.wbGain[0] - 1) * preset.wbStrength;
  const gG = 1 + (stats.wbGain[1] - 1) * preset.wbStrength;
  const gB = 1 + (stats.wbGain[2] - 1) * preset.wbStrength;

  // Fast 3x3 unsharp + color/levels pass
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

      const avgR = (src[iL] + src[iR] + src[iT] + src[iB]) / 1020;
      const avgG = (src[iL + 1] + src[iR + 1] + src[iT + 1] + src[iB + 1]) / 1020;
      const avgB = (src[iL + 2] + src[iR + 2] + src[iT + 2] + src[iB + 2]) / 1020;

      // Subtle denoise then sharpen
      r = r + (avgR - r) * (preset.denoiseStrength * 0.35);
      g = g + (avgG - g) * (preset.denoiseStrength * 0.35);
      b = b + (avgB - b) * (preset.denoiseStrength * 0.35);

      r = Math.max(0, Math.min(1, r + (r - avgR) * preset.sharpenAmount * 0.7));
      g = Math.max(0, Math.min(1, g + (g - avgG) * preset.sharpenAmount * 0.7));
      b = Math.max(0, Math.min(1, b + (b - avgB) * preset.sharpenAmount * 0.7));

      // WB + Levels + Contrast
      r = Math.max(0, Math.min(1, ((r * gR - stats.blackPt) * invRange - 0.5) * preset.contrastBoost + 0.5));
      g = Math.max(0, Math.min(1, ((g * gG - stats.blackPt) * invRange - 0.5) * preset.contrastBoost + 0.5));
      b = Math.max(0, Math.min(1, ((b * gB - stats.blackPt) * invRange - 0.5) * preset.contrastBoost + 0.5));

      dst[idx] = Math.round(r * 255);
      dst[idx + 1] = Math.round(g * 255);
      dst[idx + 2] = Math.round(b * 255);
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
      return { canvas: webglResult, engine: 'WebGL GPU' };
    }
  } catch (err) {
    console.warn('[Clarix] WebGL filter fallback to Canvas2D:', err);
  }

  const cpuResult = runCanvas2DFallback(sourceCanvas, preset, stats);
  return { canvas: cpuResult, engine: 'Canvas2D' };
}
