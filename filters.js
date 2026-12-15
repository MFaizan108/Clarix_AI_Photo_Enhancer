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
// Native-Resolution 5-Iteration Separable Richardson-Lucy Blind Deblurring
// + Crisp 2x Catmull-Rom Bicubic Upscaler (GPU WebGL < 60ms + Canvas2D CPU fallback)
// Removes optical camera defocus blur and restores crisp suit lapels, collars,
// tie patterns, fabric folds, and hair strands without waxy AI over-smoothing.
// ============================================================================

const FLIP_VERT_SHADER = `
  attribute vec2 aPos;
  varying vec2 vUv;
  void main() {
    vUv = aPos * 0.5 + 0.5;
    gl_Position = vec4(aPos, 0.0, 1.0);
  }
`;

// Exact 9-tap 1D separable Gaussian PSF (sigma = 1.50px, zero skipped pixels)
const RL_BLUR_FRAG = `
  precision highp float;
  uniform sampler2D uTex;
  uniform vec2 uDir;
  varying vec2 vUv;
  void main() {
    vec3 sum = texture2D(uTex, vUv).rgb * 0.265962;
    sum += (texture2D(uTex, clamp(vUv + uDir * 1.0, 0.0, 1.0)).rgb + texture2D(uTex, clamp(vUv - uDir * 1.0, 0.0, 1.0)).rgb) * 0.212965;
    sum += (texture2D(uTex, clamp(vUv + uDir * 2.0, 0.0, 1.0)).rgb + texture2D(uTex, clamp(vUv - uDir * 2.0, 0.0, 1.0)).rgb) * 0.109340;
    sum += (texture2D(uTex, clamp(vUv + uDir * 3.0, 0.0, 1.0)).rgb + texture2D(uTex, clamp(vUv - uDir * 3.0, 0.0, 1.0)).rgb) * 0.035994;
    sum += (texture2D(uTex, clamp(vUv + uDir * 4.0, 0.0, 1.0)).rgb + texture2D(uTex, clamp(vUv - uDir * 4.0, 0.0, 1.0)).rgb) * 0.008720;
    gl_FragColor = vec4(sum, 1.0);
  }
`;

// Bounded multiplicative RL ratio: observed / blurEst, scaled by 0.5 to fit [0, 1] FBO cleanly
const RL_RATIO_FRAG = `
  precision highp float;
  uniform sampler2D uObs;
  uniform sampler2D uBlur;
  varying vec2 vUv;
  void main() {
    vec3 obs = texture2D(uObs, vUv).rgb;
    vec3 blur = texture2D(uBlur, vUv).rgb;
    vec3 ratio = clamp((obs + vec3(0.015)) / (blur + vec3(0.015)), vec3(0.55), vec3(1.85));
    gl_FragColor = vec4(ratio * 0.5, 1.0);
  }
`;

// Edge-gated & highlight-protected RL multiplicative update
const RL_UPDATE_FRAG = `
  precision highp float;
  uniform sampler2D uEst;
  uniform sampler2D uObs;
  uniform sampler2D uCorr;
  uniform vec2 uTexel;
  uniform float uDamp;
  varying vec2 vUv;

  float luma(vec3 c) {
    return dot(c, vec3(0.2126, 0.7152, 0.0722));
  }

  void main() {
    vec3 est = texture2D(uEst, vUv).rgb;
    vec3 corr = texture2D(uCorr, vUv).rgb * 2.0;

    // 3x3 Sobel gradient on observed image keeps smooth bokeh noise-free while deblurring fabric & edges
    float tl = luma(texture2D(uObs, clamp(vUv + vec2(-1.0, -1.0) * uTexel, 0.0, 1.0)).rgb);
    float tc = luma(texture2D(uObs, clamp(vUv + vec2( 0.0, -1.0) * uTexel, 0.0, 1.0)).rgb);
    float tr = luma(texture2D(uObs, clamp(vUv + vec2( 1.0, -1.0) * uTexel, 0.0, 1.0)).rgb);
    float ml = luma(texture2D(uObs, clamp(vUv + vec2(-1.0,  0.0) * uTexel, 0.0, 1.0)).rgb);
    float mr = luma(texture2D(uObs, clamp(vUv + vec2( 1.0,  0.0) * uTexel, 0.0, 1.0)).rgb);
    float bl = luma(texture2D(uObs, clamp(vUv + vec2(-1.0,  1.0) * uTexel, 0.0, 1.0)).rgb);
    float bc = luma(texture2D(uObs, clamp(vUv + vec2( 0.0,  1.0) * uTexel, 0.0, 1.0)).rgb);
    float br = luma(texture2D(uObs, clamp(vUv + vec2( 1.0,  1.0) * uTexel, 0.0, 1.0)).rgb);
    float gx = -tl - 2.0 * ml - bl + tr + 2.0 * mr + br;
    float gy = -tl - 2.0 * tc - tr + bl + 2.0 * bc + br;
    float edgeMask = smoothstep(0.012, 0.095, sqrt(gx * gx + gy * gy));

    float em = 0.18 + 0.82 * edgeMask;
    float hiDamp = 1.0 - smoothstep(0.76, 0.96, luma(est)) * 0.55;
    vec3 mul = vec3(1.0) + (corr - vec3(1.0)) * (uDamp * em * hiDamp);
    gl_FragColor = vec4(clamp(est * mul, 0.0, 1.0), 1.0);
  }
`;

// Crisp 4x4 Catmull-Rom bicubic upscaler (preserves diagonal edges & fine patterns with zero aliasing)
const CATMULL_UPSCALER_FRAG = `
  precision highp float;
  uniform sampler2D uTex;
  uniform vec2 uSrcSize;
  varying vec2 vUv;

  vec4 cubicWeights(float f) {
    float f2 = f * f;
    float f3 = f2 * f;
    return vec4(
      -0.5 * f3 + f2 - 0.5 * f,
       1.5 * f3 - 2.5 * f2 + 1.0,
      -1.5 * f3 + 2.0 * f2 + 0.5 * f,
       0.5 * f3 - 0.5 * f2
    );
  }

  void main() {
    vec2 pos = vUv * uSrcSize - vec2(0.5);
    vec2 base = floor(pos);
    vec2 f = pos - base;
    vec4 wx = cubicWeights(f.x);
    vec4 wy = cubicWeights(f.y);
    vec2 inv = 1.0 / uSrcSize;

    vec3 col = vec3(0.0);
    for (int j = -1; j <= 2; j++) {
      float yW = j == -1 ? wy.x : (j == 0 ? wy.y : (j == 1 ? wy.z : wy.w));
      vec3 rowSum = vec3(0.0);
      for (int i = -1; i <= 2; i++) {
        float xW = i == -1 ? wx.x : (i == 0 ? wx.y : (i == 1 ? wx.z : wx.w));
        vec2 uv = clamp((base + vec2(float(i), float(j)) + vec2(0.5)) * inv, 0.0, 1.0);
        rowSum += texture2D(uTex, uv).rgb * xW;
      }
      col += rowSum * yW;
    }
    gl_FragColor = vec4(clamp(col, 0.0, 1.0), 1.0);
  }
`;

function createLinearTexture(gl) {
  const tex = gl.createTexture();
  gl.bindTexture(gl.TEXTURE_2D, tex);
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.LINEAR);
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.LINEAR);
  return tex;
}

function linkProgram(gl, vsSrc, fsSrc) {
  const vs = compileShader(gl, gl.VERTEX_SHADER, vsSrc);
  const fs = compileShader(gl, gl.FRAGMENT_SHADER, fsSrc);
  const prog = gl.createProgram();
  gl.attachShader(prog, vs);
  gl.attachShader(prog, fs);
  gl.linkProgram(prog);
  gl.deleteShader(vs);
  gl.deleteShader(fs);
  if (!gl.getProgramParameter(prog, gl.LINK_STATUS)) {
    gl.deleteProgram(prog);
    return null;
  }
  return prog;
}

function runNativeDeblurWebGL(sourceCanvas, outW, outH, iterations = 5, damp = 0.85) {
  const inW = sourceCanvas.width;
  const inH = sourceCanvas.height;

  const glCanvas = document.createElement('canvas');
  glCanvas.width = outW;
  glCanvas.height = outH;

  const gl = glCanvas.getContext('webgl', {
    preserveDrawingBuffer: true,
    premultipliedAlpha: false,
    antialias: false
  });
  if (!gl) return null;

  const releaseContext = () => {
    const loseCtx = gl.getExtension('WEBGL_lose_context');
    if (loseCtx) loseCtx.loseContext();
    glCanvas.width = 0;
    glCanvas.height = 0;
  };

  const progBlur = linkProgram(gl, FLIP_VERT_SHADER, RL_BLUR_FRAG);
  const progRatio = linkProgram(gl, FLIP_VERT_SHADER, RL_RATIO_FRAG);
  const progUpdate = linkProgram(gl, FLIP_VERT_SHADER, RL_UPDATE_FRAG);
  const progScale = linkProgram(gl, FLIP_VERT_SHADER, CATMULL_UPSCALER_FRAG);

  if (!progBlur || !progRatio || !progUpdate || !progScale) {
    if (progBlur) gl.deleteProgram(progBlur);
    if (progRatio) gl.deleteProgram(progRatio);
    if (progUpdate) gl.deleteProgram(progUpdate);
    if (progScale) gl.deleteProgram(progScale);
    releaseContext();
    return null;
  }

  const quad = new Float32Array([-1, -1, 1, -1, -1, 1, 1, 1]);
  const vbo = gl.createBuffer();
  gl.bindBuffer(gl.ARRAY_BUFFER, vbo);
  gl.bufferData(gl.ARRAY_BUFFER, quad, gl.STATIC_DRAW);

  const bindQuad = (prog) => {
    gl.useProgram(prog);
    const aPos = gl.getAttribLocation(prog, 'aPos');
    gl.enableVertexAttribArray(aPos);
    gl.vertexAttribPointer(aPos, 2, gl.FLOAT, false, 0, 0);
  };

  // Upload source flipped vertically so obsTex and all FBO textures share bottom-up UV orientation
  gl.pixelStorei(gl.UNPACK_FLIP_Y_WEBGL, true);
  const obsTex = createLinearTexture(gl);
  gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA, gl.RGBA, gl.UNSIGNED_BYTE, sourceCanvas);
  gl.pixelStorei(gl.UNPACK_FLIP_Y_WEBGL, false);

  const makeTarget = () => {
    const tex = createLinearTexture(gl);
    gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA, inW, inH, 0, gl.RGBA, gl.UNSIGNED_BYTE, null);
    const fbo = gl.createFramebuffer();
    gl.bindFramebuffer(gl.FRAMEBUFFER, fbo);
    gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0, gl.TEXTURE_2D, tex, 0);
    const ok = gl.checkFramebufferStatus(gl.FRAMEBUFFER) === gl.FRAMEBUFFER_COMPLETE;
    return { tex, fbo, ok };
  };

  const tEstA = makeTarget();
  const tEstB = makeTarget();
  const tTmp1 = makeTarget();
  const tTmp2 = makeTarget();

  const cleanup = () => {
    gl.bindFramebuffer(gl.FRAMEBUFFER, null);
    for (const t of [tEstA, tEstB, tTmp1, tTmp2]) {
      gl.deleteFramebuffer(t.fbo);
      gl.deleteTexture(t.tex);
    }
    gl.deleteTexture(obsTex);
    gl.deleteBuffer(vbo);
    gl.deleteProgram(progBlur);
    gl.deleteProgram(progRatio);
    gl.deleteProgram(progUpdate);
    gl.deleteProgram(progScale);
    releaseContext();
  };

  if (!tEstA.ok || !tEstB.ok || !tTmp1.ok || !tTmp2.ok) {
    cleanup();
    return null;
  }

  const unbindAuxUnits = () => {
    gl.activeTexture(gl.TEXTURE2);
    gl.bindTexture(gl.TEXTURE_2D, null);
    gl.activeTexture(gl.TEXTURE1);
    gl.bindTexture(gl.TEXTURE_2D, null);
    gl.activeTexture(gl.TEXTURE0);
    gl.bindTexture(gl.TEXTURE_2D, null);
  };

  const runSepBlur = (srcTex, outTarget) => {
    unbindAuxUnits();
    gl.viewport(0, 0, inW, inH);
    bindQuad(progBlur);
    gl.uniform1i(gl.getUniformLocation(progBlur, 'uTex'), 0);

    // Horizontal pass -> tTmp1
    gl.bindFramebuffer(gl.FRAMEBUFFER, tTmp1.fbo);
    gl.activeTexture(gl.TEXTURE0);
    gl.bindTexture(gl.TEXTURE_2D, srcTex);
    gl.uniform2f(gl.getUniformLocation(progBlur, 'uDir'), 1.0 / inW, 0.0);
    gl.drawArrays(gl.TRIANGLE_STRIP, 0, 4);

    // Vertical pass -> outTarget
    gl.bindFramebuffer(gl.FRAMEBUFFER, outTarget.fbo);
    gl.activeTexture(gl.TEXTURE0);
    gl.bindTexture(gl.TEXTURE_2D, tTmp1.tex);
    gl.uniform2f(gl.getUniformLocation(progBlur, 'uDir'), 0.0, 1.0 / inH);
    gl.drawArrays(gl.TRIANGLE_STRIP, 0, 4);
  };

  let curEstTex = obsTex;
  let nextEstTarget = tEstA;

  for (let iter = 0; iter < iterations; iter++) {
    // 1. blurEst = PSF(curEst) -> tTmp2
    runSepBlur(curEstTex, tTmp2);

    // 2. ratio = clamp(obs / blurEst) * 0.5 -> tTmp1
    unbindAuxUnits();
    gl.viewport(0, 0, inW, inH);
    gl.bindFramebuffer(gl.FRAMEBUFFER, tTmp1.fbo);
    bindQuad(progRatio);
    gl.activeTexture(gl.TEXTURE0);
    gl.bindTexture(gl.TEXTURE_2D, obsTex);
    gl.uniform1i(gl.getUniformLocation(progRatio, 'uObs'), 0);
    gl.activeTexture(gl.TEXTURE1);
    gl.bindTexture(gl.TEXTURE_2D, tTmp2.tex);
    gl.uniform1i(gl.getUniformLocation(progRatio, 'uBlur'), 1);
    gl.drawArrays(gl.TRIANGLE_STRIP, 0, 4);

    // 3. corr = PSF(ratio): H-blur tTmp1 -> tTmp2, V-blur tTmp2 -> tTmp1
    unbindAuxUnits();
    bindQuad(progBlur);
    gl.uniform1i(gl.getUniformLocation(progBlur, 'uTex'), 0);
    gl.bindFramebuffer(gl.FRAMEBUFFER, tTmp2.fbo);
    gl.activeTexture(gl.TEXTURE0);
    gl.bindTexture(gl.TEXTURE_2D, tTmp1.tex);
    gl.uniform2f(gl.getUniformLocation(progBlur, 'uDir'), 1.0 / inW, 0.0);
    gl.drawArrays(gl.TRIANGLE_STRIP, 0, 4);

    gl.bindFramebuffer(gl.FRAMEBUFFER, tTmp1.fbo);
    gl.activeTexture(gl.TEXTURE0);
    gl.bindTexture(gl.TEXTURE_2D, tTmp2.tex);
    gl.uniform2f(gl.getUniformLocation(progBlur, 'uDir'), 0.0, 1.0 / inH);
    gl.drawArrays(gl.TRIANGLE_STRIP, 0, 4);

    // 4. estNext = damped RL update(curEstTex, obsTex, corr=tTmp1) -> nextEstTarget
    unbindAuxUnits();
    gl.bindFramebuffer(gl.FRAMEBUFFER, nextEstTarget.fbo);
    bindQuad(progUpdate);
    gl.activeTexture(gl.TEXTURE0);
    gl.bindTexture(gl.TEXTURE_2D, curEstTex);
    gl.uniform1i(gl.getUniformLocation(progUpdate, 'uEst'), 0);
    gl.activeTexture(gl.TEXTURE1);
    gl.bindTexture(gl.TEXTURE_2D, obsTex);
    gl.uniform1i(gl.getUniformLocation(progUpdate, 'uObs'), 1);
    gl.activeTexture(gl.TEXTURE2);
    gl.bindTexture(gl.TEXTURE_2D, tTmp1.tex);
    gl.uniform1i(gl.getUniformLocation(progUpdate, 'uCorr'), 2);
    gl.uniform2f(gl.getUniformLocation(progUpdate, 'uTexel'), 1.0 / inW, 1.0 / inH);
    gl.uniform1f(gl.getUniformLocation(progUpdate, 'uDamp'), damp);
    gl.drawArrays(gl.TRIANGLE_STRIP, 0, 4);

    curEstTex = nextEstTarget.tex;
    nextEstTarget = nextEstTarget === tEstA ? tEstB : tEstA;
  }

  // Final pass: Crisp 4x4 Catmull-Rom bicubic upscale to outW x outH
  unbindAuxUnits();
  gl.bindFramebuffer(gl.FRAMEBUFFER, null);
  gl.viewport(0, 0, outW, outH);
  bindQuad(progScale);
  gl.activeTexture(gl.TEXTURE0);
  gl.bindTexture(gl.TEXTURE_2D, curEstTex);
  gl.uniform1i(gl.getUniformLocation(progScale, 'uTex'), 0);
  gl.uniform2f(gl.getUniformLocation(progScale, 'uSrcSize'), inW, inH);
  gl.drawArrays(gl.TRIANGLE_STRIP, 0, 4);
  gl.finish();

  const outCanvas = document.createElement('canvas');
  outCanvas.width = outW;
  outCanvas.height = outH;
  outCanvas.getContext('2d').drawImage(glCanvas, 0, 0);

  cleanup();
  return outCanvas;
}

function runNativeDeblurCPU(sourceCanvas, outW, outH, iterations = 5, damp = 0.85) {
  const inW = sourceCanvas.width;
  const inH = sourceCanvas.height;
  const n = inW * inH;

  const work = document.createElement('canvas');
  work.width = inW;
  work.height = inH;
  const wctx = work.getContext('2d', { willReadFrequently: true });
  wctx.drawImage(sourceCanvas, 0, 0);
  const imgData = wctx.getImageData(0, 0, inW, inH);
  const data = imgData.data;

  const obs = new Float32Array(n * 3);
  for (let i = 0, p = 0, b = 0; i < n; i++, p += 4, b += 3) {
    obs[b] = data[p] / 255;
    obs[b + 1] = data[p + 1] / 255;
    obs[b + 2] = data[p + 2] / 255;
  }

  const kernel = [0.008720, 0.035994, 0.109340, 0.212965, 0.265962, 0.212965, 0.109340, 0.035994, 0.008720];
  const r = 4;
  const tmp = new Float32Array(n * 3);
  const sepBlur = (buf, dst) => {
    for (let y = 0; y < inH; y++) {
      const row = y * inW;
      for (let x = 0; x < inW; x++) {
        let sr = 0, sg = 0, sb = 0;
        for (let k = -r; k <= r; k++) {
          const sp = (row + Math.max(0, Math.min(inW - 1, x + k))) * 3;
          const kw = kernel[k + r];
          sr += buf[sp] * kw; sg += buf[sp + 1] * kw; sb += buf[sp + 2] * kw;
        }
        const dp = (row + x) * 3;
        tmp[dp] = sr; tmp[dp + 1] = sg; tmp[dp + 2] = sb;
      }
    }
    for (let y = 0; y < inH; y++) {
      for (let x = 0; x < inW; x++) {
        let sr = 0, sg = 0, sb = 0;
        for (let k = -r; k <= r; k++) {
          const sp = (Math.max(0, Math.min(inH - 1, y + k)) * inW + x) * 3;
          const kw = kernel[k + r];
          sr += tmp[sp] * kw; sg += tmp[sp + 1] * kw; sb += tmp[sp + 2] * kw;
        }
        const dp = (y * inW + x) * 3;
        dst[dp] = sr; dst[dp + 1] = sg; dst[dp + 2] = sb;
      }
    }
  };

  const lumAt = (buf, idx) => 0.2126 * buf[idx * 3] + 0.7152 * buf[idx * 3 + 1] + 0.0722 * buf[idx * 3 + 2];
  const edgeMask = new Float32Array(n);
  for (let y = 0; y < inH; y++) {
    const yT = Math.max(0, y - 1) * inW, yB = Math.min(inH - 1, y + 1) * inW, yC = y * inW;
    for (let x = 0; x < inW; x++) {
      const xL = Math.max(0, x - 1), xR = Math.min(inW - 1, x + 1);
      const grad = Math.hypot(lumAt(obs, yC + xR) - lumAt(obs, yC + xL), lumAt(obs, yB + x) - lumAt(obs, yT + x)) * 2.0;
      const t = Math.max(0, Math.min(1, (grad - 0.012) / 0.083));
      edgeMask[yC + x] = t * t * (3.0 - 2.0 * t);
    }
  }

  const est = new Float32Array(obs);
  const scratchA = new Float32Array(n * 3);
  const scratchB = new Float32Array(n * 3);

  for (let iter = 0; iter < iterations; iter++) {
    sepBlur(est, scratchA);
    for (let i = 0; i < n * 3; i++) {
      scratchB[i] = Math.max(0.55, Math.min(1.85, (obs[i] + 0.015) / (scratchA[i] + 0.015)));
    }
    sepBlur(scratchB, scratchA);
    for (let i = 0, b = 0; i < n; i++, b += 3) {
      const em = 0.18 + 0.82 * edgeMask[i];
      const yVal = 0.2126 * est[b] + 0.7152 * est[b + 1] + 0.0722 * est[b + 2];
      const hiDamp = 1.0 - Math.max(0, Math.min(1, (yVal - 0.76) / 0.20)) * 0.55;
      const w = damp * em * hiDamp;
      for (let c = 0; c < 3; c++) {
        est[b + c] = Math.max(0, Math.min(1, est[b + c] * (1.0 + (scratchA[b + c] - 1.0) * w)));
      }
    }
  }

  for (let i = 0, p = 0, b = 0; i < n; i++, p += 4, b += 3) {
    data[p] = Math.round(est[b] * 255);
    data[p + 1] = Math.round(est[b + 1] * 255);
    data[p + 2] = Math.round(est[b + 2] * 255);
    data[p + 3] = 255;
  }
  wctx.putImageData(imgData, 0, 0);

  const outCanvas = document.createElement('canvas');
  outCanvas.width = outW;
  outCanvas.height = outH;
  const octx = outCanvas.getContext('2d');
  octx.imageSmoothingEnabled = true;
  octx.imageSmoothingQuality = 'high';
  octx.drawImage(work, 0, 0, outW, outH);
  work.width = 0;
  work.height = 0;
  return outCanvas;
}

/**
 * Public entry point: Fast GPU Native-Resolution 5-Iteration Separable Richardson-Lucy Deblur
 * + Crisp Catmull-Rom 2x HD Upscale (< 60ms WebGL, preserves natural fabric & tie patterns).
 */
export function runNativeDeblurAndUpscale(
  sourceCanvas,
  { targetScale = 2, maxOutputSide = 2048, iterations = 5, damp = 0.85 } = {}
) {
  const inW = sourceCanvas.width;
  const inH = sourceCanvas.height;
  const desiredW = Math.round(inW * targetScale);
  const desiredH = Math.round(inH * targetScale);
  const longestOut = Math.max(desiredW, desiredH);
  const capRatio = longestOut > maxOutputSide ? maxOutputSide / longestOut : 1;
  const outW = Math.max(inW, Math.round(desiredW * capRatio));
  const outH = Math.max(inH, Math.round(desiredH * capRatio));

  try {
    const glOut = runNativeDeblurWebGL(sourceCanvas, outW, outH, iterations, damp);
    if (glOut) return { canvas: glOut, width: outW, height: outH };
  } catch (err) {
    console.warn('[Clarix] Native RL deblur fallback:', err);
  }

  const cpuOut = runNativeDeblurCPU(sourceCanvas, outW, outH, iterations, damp);
  return { canvas: cpuOut, width: outW, height: outH };
}

// ============================================================================
// Unified Final Polish Pass (Edge-Gated Micro-Clarity + Contrast + Dark-Selfie Recovery)
// Applied after GFPGAN face compositing so face, neck, collar, and suit share unified HD sharpness.
// ============================================================================

const CLARITY_FRAG_SHADER = `
  precision highp float;
  uniform sampler2D uTex;
  uniform vec2 uTexel;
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
    return 1.0 - smoothstep(0.55, 1.05, r);
  }

  vec3 sampleBlur(vec2 r) {
    return (
      texture2D(uTex, vUv).rgb * 4.0 +
      texture2D(uTex, clamp(vUv + vec2(-r.x, 0.0), 0.0, 1.0)).rgb * 2.0 +
      texture2D(uTex, clamp(vUv + vec2( r.x, 0.0), 0.0, 1.0)).rgb * 2.0 +
      texture2D(uTex, clamp(vUv + vec2(0.0, -r.y), 0.0, 1.0)).rgb * 2.0 +
      texture2D(uTex, clamp(vUv + vec2(0.0,  r.y), 0.0, 1.0)).rgb * 2.0 +
      texture2D(uTex, clamp(vUv + vec2(-r.x, -r.y), 0.0, 1.0)).rgb +
      texture2D(uTex, clamp(vUv + vec2( r.x, -r.y), 0.0, 1.0)).rgb +
      texture2D(uTex, clamp(vUv + vec2(-r.x,  r.y), 0.0, 1.0)).rgb +
      texture2D(uTex, clamp(vUv + vec2( r.x,  r.y), 0.0, 1.0)).rgb
    ) / 16.0;
  }

  vec3 unsharpLayer(vec3 center, vec3 blur, float limit, float strength, float hiDamp) {
    vec3 d = clamp(center - blur, vec3(-limit), vec3(limit));
    return (max(d, vec3(0.0)) * hiDamp + min(d, vec3(0.0))) * strength;
  }

  vec3 compressHighlights(vec3 c) {
    const float knee = 0.85;
    const float headroom = 0.145;
    vec3 over = max(c - vec3(knee), vec3(0.0));
    vec3 rolled = vec3(knee) + (headroom * over) / (headroom + over);
    return mix(c, rolled, step(vec3(knee), c));
  }

  void main() {
    vec3 center = texture2D(uTex, vUv).rgb;
    float cLuma = luma(center);

    float fMask = max(
      faceEllipseMask(vUv, uFace0),
      max(faceEllipseMask(vUv, uFace1), faceEllipseMask(vUv, uFace2))
    );

    // 1. 3x3 Sobel edge mask keeps background bokeh smooth and noise-free
    float tl = luma(texture2D(uTex, clamp(vUv + vec2(-1.0, -1.0) * uTexel, 0.0, 1.0)).rgb);
    float tc = luma(texture2D(uTex, clamp(vUv + vec2( 0.0, -1.0) * uTexel, 0.0, 1.0)).rgb);
    float tr = luma(texture2D(uTex, clamp(vUv + vec2( 1.0, -1.0) * uTexel, 0.0, 1.0)).rgb);
    float ml = luma(texture2D(uTex, clamp(vUv + vec2(-1.0,  0.0) * uTexel, 0.0, 1.0)).rgb);
    float mr = luma(texture2D(uTex, clamp(vUv + vec2( 1.0,  0.0) * uTexel, 0.0, 1.0)).rgb);
    float bl = luma(texture2D(uTex, clamp(vUv + vec2(-1.0,  1.0) * uTexel, 0.0, 1.0)).rgb);
    float bc = luma(texture2D(uTex, clamp(vUv + vec2( 0.0,  1.0) * uTexel, 0.0, 1.0)).rgb);
    float br = luma(texture2D(uTex, clamp(vUv + vec2( 1.0,  1.0) * uTexel, 0.0, 1.0)).rgb);
    float gx = -tl - 2.0 * ml - bl + tr + 2.0 * mr + br;
    float gy = -tl - 2.0 * tc - tr + bl + 2.0 * bc + br;
    float edgeMask = smoothstep(0.010, 0.085, sqrt(gx * gx + gy * gy));

    // 2. Crisp post-upscale micro-clarity (1.2px fine + 2.8px structure)
    // Face gets 30% polish so GFPGAN hair/eyes blend seamlessly with RL-deblurred collar & suit
    vec3 blurFine = sampleBlur(uTexel * 1.2);
    vec3 blurMed  = sampleBlur(uTexel * 2.8);

    float nonFaceGain = mix(1.0, 0.30, fMask);
    float hiDamp = 1.0 - smoothstep(0.74, 0.95, cLuma);
    float gate = edgeMask * nonFaceGain;

    vec3 fineSharp = unsharpLayer(center, blurFine, 0.13, 0.56 * gate, hiDamp);
    vec3 medSharp  = unsharpLayer(center, blurMed,  0.10, 0.30 * gate, hiDamp);

    vec3 col = clamp(center + fineSharp + medSharp, 0.0, 1.0);

    // 3. Automatic Dark-Selfie Luminance Recovery (<0.42 luma)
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

    // 4. Subtle edge-preserving contrast boost (1.06) + highlight roll-off
    float contrastBoost = 1.0 + 0.06 * (0.20 + 0.80 * edgeMask) * nonFaceGain;
    col = clamp((col - 0.5) * contrastBoost + 0.5, 0.0, 1.0);
    col = clamp(compressHighlights(max(col, vec3(0.0))), 0.0, 1.0);

    gl_FragColor = vec4(col, 1.0);
  }
`;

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
      const x0 = Math.max(0, Math.floor((box.x + box.size * 0.20) * scale));
      const y0 = Math.max(0, Math.floor((box.y + box.size * 0.20) * scale));
      const x1 = Math.min(sw, Math.ceil((box.x + box.size * 0.80) * scale));
      const y1 = Math.min(sh, Math.ceil((box.y + box.size * 0.80) * scale));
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
  const cx = (box.x + box.size * 0.50) / width;
  const cy = (box.y + box.size * 0.50) / height;
  const rx = (box.size * 0.34) / width;
  const ry = (box.size * 0.40) / height;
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

  const releaseContext = () => {
    const loseCtx = gl.getExtension('WEBGL_lose_context');
    if (loseCtx) loseCtx.loseContext();
    glCanvas.width = 0;
    glCanvas.height = 0;
  };

  const program = linkProgram(gl, VERT_SHADER, CLARITY_FRAG_SHADER);
  if (!program) {
    releaseContext();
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

  const tex = createLinearTexture(gl);
  gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA, gl.RGBA, gl.UNSIGNED_BYTE, sourceCanvas);

  gl.uniform1i(gl.getUniformLocation(program, 'uTex'), 0);
  gl.uniform2f(gl.getUniformLocation(program, 'uTexel'), 1.0 / w, 1.0 / h);
  gl.uniform1f(gl.getUniformLocation(program, 'uAutoLift'), autoLift);
  gl.uniform4fv(gl.getUniformLocation(program, 'uFace0'), new Float32Array(packFaceUniform(faceBoxes[0], w, h)));
  gl.uniform4fv(gl.getUniformLocation(program, 'uFace1'), new Float32Array(packFaceUniform(faceBoxes[1], w, h)));
  gl.uniform4fv(gl.getUniformLocation(program, 'uFace2'), new Float32Array(packFaceUniform(faceBoxes[2], w, h)));

  gl.drawArrays(gl.TRIANGLE_STRIP, 0, 4);
  gl.finish();

  const outCanvas = document.createElement('canvas');
  outCanvas.width = w;
  outCanvas.height = h;
  outCanvas.getContext('2d').drawImage(glCanvas, 0, 0);

  gl.deleteTexture(tex);
  gl.deleteBuffer(vbo);
  gl.deleteProgram(program);
  releaseContext();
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
  const src = new Uint8ClampedArray(imgData.data);
  const dst = imgData.data;

  const packedFaces = faceBoxes.slice(0, 3).map((b) => ({
    cx: b.x + b.size * 0.50,
    cy: b.y + b.size * 0.50,
    rx: Math.max(1, b.size * 0.34),
    ry: Math.max(1, b.size * 0.40)
  }));

  const gammaExp = 1.0 - autoLift * 0.34;
  const clampD = (v, lim) => Math.max(-lim, Math.min(lim, v));
  const sampleBlur9 = (x, y, rad) => {
    const x0 = Math.max(0, x - rad), x1 = Math.min(w - 1, x + rad);
    const y0 = Math.max(0, y - rad) * w, y1 = Math.min(h - 1, y + rad) * w;
    const yc = y * w;
    const c = (yc + x) * 4;
    const l = (yc + x0) * 4, r = (yc + x1) * 4;
    const t = (y0 + x) * 4, b = (y1 + x) * 4;
    const tl = (y0 + x0) * 4, tr = (y0 + x1) * 4;
    const bl = (y1 + x0) * 4, br = (y1 + x1) * 4;
    const inv = 1 / 4080;
    return [
      (src[c] * 4 + (src[l] + src[r] + src[t] + src[b]) * 2 + src[tl] + src[tr] + src[bl] + src[br]) * inv,
      (src[c + 1] * 4 + (src[l + 1] + src[r + 1] + src[t + 1] + src[b + 1]) * 2 + src[tl + 1] + src[tr + 1] + src[bl + 1] + src[br + 1]) * inv,
      (src[c + 2] * 4 + (src[l + 2] + src[r + 2] + src[t + 2] + src[b + 2]) * 2 + src[tl + 2] + src[tr + 2] + src[bl + 2] + src[br + 2]) * inv
    ];
  };

  for (let y = 0; y < h; y++) {
    const yCurr = y * w;
    const yT = Math.max(0, y - 1) * w;
    const yB = Math.min(h - 1, y + 1) * w;

    for (let x = 0; x < w; x++) {
      const idx = (yCurr + x) * 4;
      const xL = Math.max(0, x - 1);
      const xR = Math.min(w - 1, x + 1);

      let fMask = 0;
      for (const fb of packedFaces) {
        const dist = Math.hypot((x - fb.cx) / fb.rx, (y - fb.cy) / fb.ry);
        if (dist < 1.05) {
          const t = Math.max(0, Math.min(1, (dist - 0.55) / 0.50));
          const m = 1.0 - t * t * (3.0 - 2.0 * t);
          if (m > fMask) fMask = m;
        }
      }

      const r = src[idx] / 255;
      const g = src[idx + 1] / 255;
      const b = src[idx + 2] / 255;
      const cLuma = 0.2126 * r + 0.7152 * g + 0.0722 * b;

      const iL = (yCurr + xL) * 4, iR = (yCurr + xR) * 4;
      const iT = (yT + x) * 4, iB = (yB + x) * 4;
      const lumL = (0.2126 * src[iL] + 0.7152 * src[iL + 1] + 0.0722 * src[iL + 2]) / 255;
      const lumR = (0.2126 * src[iR] + 0.7152 * src[iR + 1] + 0.0722 * src[iR + 2]) / 255;
      const lumT = (0.2126 * src[iT] + 0.7152 * src[iT + 1] + 0.0722 * src[iT + 2]) / 255;
      const lumB = (0.2126 * src[iB] + 0.7152 * src[iB + 1] + 0.0722 * src[iB + 2]) / 255;

      const grad = Math.hypot(lumR - lumL, lumB - lumT) * 2.0;
      const gt = Math.max(0, Math.min(1, (grad - 0.010) / 0.075));
      const edgeMask = gt * gt * (3.0 - 2.0 * gt);

      const blurFine = sampleBlur9(x, y, 1);
      const blurMed = sampleBlur9(x, y, 3);

      const nonFaceGain = 1.0 - fMask * 0.70;
      const hiDamp = Math.max(0, Math.min(1, 1 - (cLuma - 0.74) / 0.21));
      const gate = edgeMask * nonFaceGain;
      const fineAmt = 0.56 * gate;
      const medAmt = 0.30 * gate;

      const applyD = (d, amt) => (d > 0 ? d * hiDamp : d) * amt;
      let outR = Math.max(0, Math.min(1, r + applyD(clampD(r - blurFine[0], 0.13), fineAmt) + applyD(clampD(r - blurMed[0], 0.10), medAmt)));
      let outG = Math.max(0, Math.min(1, g + applyD(clampD(g - blurFine[1], 0.13), fineAmt) + applyD(clampD(g - blurMed[1], 0.10), medAmt)));
      let outB = Math.max(0, Math.min(1, b + applyD(clampD(b - blurFine[2], 0.13), fineAmt) + applyD(clampD(b - blurMed[2], 0.10), medAmt)));

      if (autoLift > 0.005) {
        const yVal = Math.max(0.0005, 0.2126 * outR + 0.7152 * outG + 0.0722 * outB);
        const lifted = Math.pow(yVal, gammaExp) + Math.pow(Math.max(0, 1 - yVal * 1.15), 1.9) * autoLift * 0.22;
        const sc = Math.max(1, Math.min(2.15, Math.min(0.96, lifted) / yVal));
        outR *= sc;
        outG *= sc;
        outB *= sc;
      }

      const contrastBoost = 1.0 + 0.06 * (0.20 + 0.80 * edgeMask) * nonFaceGain;
      outR = Math.max(0, Math.min(1, (outR - 0.5) * contrastBoost + 0.5));
      outG = Math.max(0, Math.min(1, (outG - 0.5) * contrastBoost + 0.5));
      outB = Math.max(0, Math.min(1, (outB - 0.5) * contrastBoost + 0.5));

      dst[idx] = Math.round(softCompressHighlight(outR) * 255);
      dst[idx + 1] = Math.round(softCompressHighlight(outG) * 255);
      dst[idx + 2] = Math.round(softCompressHighlight(outB) * 255);
      dst[idx + 3] = 255;
    }
  }

  ctx.putImageData(imgData, 0, 0);
  return outCanvas;
}

/**
 * Unified final polish pass: edge-gated micro-clarity + 1.06 contrast + dark-selfie recovery.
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
