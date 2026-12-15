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
// 2-Pass Iterative Multi-Scale Deconvolution (Van Cittert / additive Richardson-Lucy)
// Pass 1: 1.6px Gaussian PSF @ 0.95 gain  ->  Pass 2: 3.8px Gaussian PSF @ 0.65 gain
// Each pass re-blurs the current estimate and adds back the clamped (+-0.22) residual
// against the observed image, gated by an edge mask so smooth bokeh stays noise-free
// while suit lapels, ties, collars, fabric folds & hair are genuinely deblurred.
// ============================================================================

const CLARITY_FRAG_SHADER = `
  precision highp float;
  uniform sampler2D uEst;      // current estimate (source for pass 1, FBO result for pass 2)
  uniform sampler2D uObs;      // original observed (blurry) image
  uniform float uFlipEst;      // 1.0 when uEst is an FBO texture (vertically flipped)
  uniform vec2 uTexel;
  uniform float uRadius;       // Gaussian PSF radius in px (kernel half-width)
  uniform float uGain;         // edge reconstruction gain
  uniform float uFinal;        // 1.0 on the last pass: apply tone, contrast & highlight roll-off
  uniform float uAutoLift;
  uniform float uSkinBrighten;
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
    return 1.0 - smoothstep(0.50, 1.05, r);
  }

  vec3 est(vec2 uv) {
    uv = clamp(uv, 0.0, 1.0);
    return texture2D(uEst, vec2(uv.x, mix(uv.y, 1.0 - uv.y, uFlipEst))).rgb;
  }

  // 5x5-tap Gaussian PSF spanning +-radius (sigma = radius / 2), re-blurring the current estimate
  vec3 gaussPSF(vec2 uv, float radius) {
    vec2 stepUv = uTexel * (radius * 0.5);
    vec3 sum = vec3(0.0);
    float wsum = 0.0;
    for (int j = -2; j <= 2; j++) {
      for (int i = -2; i <= 2; i++) {
        float w = exp(-0.5 * float(i * i + j * j));
        sum += est(uv + vec2(float(i), float(j)) * stepUv) * w;
        wsum += w;
      }
    }
    return sum / wsum;
  }

  vec3 compressHighlights(vec3 c) {
    const float knee = 0.85;
    const float headroom = 0.145;
    vec3 over = max(c - vec3(knee), vec3(0.0));
    vec3 rolled = vec3(knee) + (headroom * over) / (headroom + over);
    return mix(c, rolled, step(vec3(knee), c));
  }

  void main() {
    vec3 observed = texture2D(uObs, vUv).rgb;
    vec3 current = est(vUv);
    float cLuma = luma(current);

    float fMask = max(
      faceEllipseMask(vUv, uFace0),
      max(faceEllipseMask(vUv, uFace1), faceEllipseMask(vUv, uFace2))
    );

    // 1. 3x3 Sobel gradient edge mask on the current estimate (keeps flat bokeh smooth)
    float tl = luma(est(vUv + vec2(-1.0, -1.0) * uTexel));
    float tc = luma(est(vUv + vec2( 0.0, -1.0) * uTexel));
    float tr = luma(est(vUv + vec2( 1.0, -1.0) * uTexel));
    float ml = luma(est(vUv + vec2(-1.0,  0.0) * uTexel));
    float mr = luma(est(vUv + vec2( 1.0,  0.0) * uTexel));
    float bl = luma(est(vUv + vec2(-1.0,  1.0) * uTexel));
    float bc = luma(est(vUv + vec2( 0.0,  1.0) * uTexel));
    float br = luma(est(vUv + vec2( 1.0,  1.0) * uTexel));
    float gx = -tl - 2.0 * ml - bl + tr + 2.0 * mr + br;
    float gy = -tl - 2.0 * tc - tr + bl + 2.0 * bc + br;
    float edgeMask = smoothstep(0.010, 0.08, sqrt(gx * gx + gy * gy));

    // 2. Iterative deconvolution step: est += gain * clamp(observed - PSF * est)
    // Face keeps 40% gain so face, neck, collar & suit share unified optical sharpness
    float nonFaceGain = mix(1.0, 0.40, fMask);
    float hiDamp = 1.0 - smoothstep(0.72, 0.94, cLuma);
    float gate = edgeMask * nonFaceGain;

    vec3 reblurred = gaussPSF(vUv, uRadius);
    vec3 residual = clamp(observed - reblurred, vec3(-0.22), vec3(0.22));
    residual = max(residual, vec3(0.0)) * hiDamp + min(residual, vec3(0.0));
    vec3 col = clamp(current + residual * (uGain * gate), 0.0, 1.0);

    if (uFinal > 0.5) {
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

      // 3b. Natural Skin & Low-Light Brightening (highlight-protected, preserves white shirts)
      if (uSkinBrighten > 0.5) {
        float cb = 0.5 - 0.168736 * col.r - 0.331264 * col.g + 0.5 * col.b;
        float cr = 0.5 + 0.5 * col.r - 0.418688 * col.g - 0.081312 * col.b;
        float ySkin = luma(col);
        float crMask = smoothstep(0.505, 0.538, cr) * (1.0 - smoothstep(0.675, 0.715, cr));
        float cbMask = smoothstep(0.290, 0.322, cb) * (1.0 - smoothstep(0.482, 0.515, cb));
        float lumMask = smoothstep(0.08, 0.20, ySkin) * (1.0 - smoothstep(0.74, 0.93, ySkin));
        float skinW = clamp(crMask * cbMask * lumMask * (1.0 + 0.35 * fMask), 0.0, 1.0);
        if (skinW > 0.01) {
          float hiSafe = 1.0 - smoothstep(0.70, 0.92, ySkin);
          float lift = 0.085 * pow(max(ySkin, 0.02), 0.62) * hiSafe * skinW;
          col = clamp(col + vec3(lift * 1.06, lift * 1.01, lift * 0.94), 0.0, 1.0);
        }
      }

      // 4. Subtle edge-preserving contrast boost (1.06) for defined lapels, collars & ties
      float contrastBoost = 1.0 + 0.06 * (0.20 + 0.80 * edgeMask) * nonFaceGain;
      col = clamp((col - 0.5) * contrastBoost + 0.5, 0.0, 1.0);

      col = clamp(compressHighlights(max(col, vec3(0.0))), 0.0, 1.0);
    }

    gl_FragColor = vec4(col, 1.0);
  }
`;

const DECONV_PASSES = [
  { radius: 1.6, gain: 0.95 },
  { radius: 3.8, gain: 0.65 }
];
const DECONV_CLAMP = 0.22;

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
      const x0 = Math.max(0, Math.floor((box.x + box.size * 0.18) * scale));
      const y0 = Math.max(0, Math.floor((box.y + box.size * 0.18) * scale));
      const x1 = Math.min(sw, Math.ceil((box.x + box.size * 0.82) * scale));
      const y1 = Math.min(sh, Math.ceil((box.y + box.size * 0.82) * scale));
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
  // Centered on 1.55x (-4%) head crop
  const cx = (box.x + box.size * 0.50) / width;
  const cy = (box.y + box.size * 0.48) / height;
  const rx = (box.size * 0.36) / width;
  const ry = (box.size * 0.42) / height;
  return [cx, cy, rx, ry];
}

function createLinearTexture(gl) {
  const tex = gl.createTexture();
  gl.bindTexture(gl.TEXTURE_2D, tex);
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.LINEAR);
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.LINEAR);
  return tex;
}

function runClarityWebGL(sourceCanvas, faceBoxes, autoLift, skinBrighten = true) {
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
  const fs = compileShader(gl, gl.FRAGMENT_SHADER, CLARITY_FRAG_SHADER);
  const program = gl.createProgram();
  gl.attachShader(program, vs);
  gl.attachShader(program, fs);
  gl.linkProgram(program);

  const releaseContext = () => {
    const loseCtx = gl.getExtension('WEBGL_lose_context');
    if (loseCtx) loseCtx.loseContext();
    glCanvas.width = 0;
    glCanvas.height = 0;
  };

  if (!gl.getProgramParameter(program, gl.LINK_STATUS)) {
    gl.deleteProgram(program);
    gl.deleteShader(vs);
    gl.deleteShader(fs);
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

  // Observed (original) texture
  const srcTex = createLinearTexture(gl);
  gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA, gl.RGBA, gl.UNSIGNED_BYTE, sourceCanvas);

  // Intermediate estimate texture + framebuffer for pass 1
  const estTex = createLinearTexture(gl);
  gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA, w, h, 0, gl.RGBA, gl.UNSIGNED_BYTE, null);
  const fbo = gl.createFramebuffer();
  gl.bindFramebuffer(gl.FRAMEBUFFER, fbo);
  gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0, gl.TEXTURE_2D, estTex, 0);
  const fboOk = gl.checkFramebufferStatus(gl.FRAMEBUFFER) === gl.FRAMEBUFFER_COMPLETE;

  const cleanup = () => {
    gl.bindFramebuffer(gl.FRAMEBUFFER, null);
    gl.deleteFramebuffer(fbo);
    gl.deleteTexture(estTex);
    gl.deleteTexture(srcTex);
    gl.deleteBuffer(vbo);
    gl.deleteProgram(program);
    gl.deleteShader(vs);
    gl.deleteShader(fs);
    releaseContext();
  };

  if (!fboOk) {
    cleanup();
    return null;
  }

  const loc = (name) => gl.getUniformLocation(program, name);
  gl.uniform1i(loc('uEst'), 0);
  gl.uniform1i(loc('uObs'), 1);
  gl.uniform2f(loc('uTexel'), 1.0 / w, 1.0 / h);
  gl.uniform1f(loc('uAutoLift'), autoLift);
  gl.uniform1f(loc('uSkinBrighten'), skinBrighten ? 1.0 : 0.0);
  gl.uniform4fv(loc('uFace0'), new Float32Array(packFaceUniform(faceBoxes[0], w, h)));
  gl.uniform4fv(loc('uFace1'), new Float32Array(packFaceUniform(faceBoxes[1], w, h)));
  gl.uniform4fv(loc('uFace2'), new Float32Array(packFaceUniform(faceBoxes[2], w, h)));

  gl.activeTexture(gl.TEXTURE1);
  gl.bindTexture(gl.TEXTURE_2D, srcTex);

  // Pass 1: 1.6px PSF @ 0.95 gain, estimate = observed, render into FBO
  gl.bindFramebuffer(gl.FRAMEBUFFER, fbo);
  gl.activeTexture(gl.TEXTURE0);
  gl.bindTexture(gl.TEXTURE_2D, srcTex);
  gl.uniform1f(loc('uFlipEst'), 0.0);
  gl.uniform1f(loc('uRadius'), DECONV_PASSES[0].radius);
  gl.uniform1f(loc('uGain'), DECONV_PASSES[0].gain);
  gl.uniform1f(loc('uFinal'), 0.0);
  gl.drawArrays(gl.TRIANGLE_STRIP, 0, 4);

  // Pass 2: 3.8px PSF @ 0.65 gain on the pass-1 estimate, plus final tone, to the canvas
  gl.bindFramebuffer(gl.FRAMEBUFFER, null);
  gl.activeTexture(gl.TEXTURE0);
  gl.bindTexture(gl.TEXTURE_2D, estTex);
  gl.uniform1f(loc('uFlipEst'), 1.0);
  gl.uniform1f(loc('uRadius'), DECONV_PASSES[1].radius);
  gl.uniform1f(loc('uGain'), DECONV_PASSES[1].gain);
  gl.uniform1f(loc('uFinal'), 1.0);
  gl.drawArrays(gl.TRIANGLE_STRIP, 0, 4);
  gl.finish();

  const outCanvas = document.createElement('canvas');
  outCanvas.width = w;
  outCanvas.height = h;
  outCanvas.getContext('2d').drawImage(glCanvas, 0, 0);

  cleanup();
  return outCanvas;
}

function runClarityCanvas2DFallback(sourceCanvas, faceBoxes, autoLift, skinBrighten = true) {
  const w = sourceCanvas.width;
  const h = sourceCanvas.height;
  const n = w * h;
  const outCanvas = document.createElement('canvas');
  outCanvas.width = w;
  outCanvas.height = h;
  const ctx = outCanvas.getContext('2d', { willReadFrequently: true });
  ctx.drawImage(sourceCanvas, 0, 0);

  const imgData = ctx.getImageData(0, 0, w, h);
  const dst = imgData.data;

  const obs = new Float32Array(n * 3);
  for (let i = 0, p = 0, b = 0; i < n; i++, p += 4, b += 3) {
    obs[b] = dst[p] / 255;
    obs[b + 1] = dst[p + 1] / 255;
    obs[b + 2] = dst[p + 2] / 255;
  }

  // Precompute face mask -> nonFaceGain = mix(1.0, 0.40, fMask)
  const packedFaces = faceBoxes.slice(0, 3).map((bx) => ({
    cx: bx.x + bx.size * 0.50,
    cy: bx.y + bx.size * 0.48,
    rx: Math.max(1, bx.size * 0.36),
    ry: Math.max(1, bx.size * 0.42)
  }));
  const nonFaceGain = new Float32Array(n).fill(1);
  if (packedFaces.length > 0) {
    for (let y = 0; y < h; y++) {
      for (let x = 0; x < w; x++) {
        let fMask = 0;
        for (const fb of packedFaces) {
          const dist = Math.hypot((x - fb.cx) / fb.rx, (y - fb.cy) / fb.ry);
          if (dist < 1.05) {
            const t = Math.max(0, Math.min(1, (dist - 0.50) / 0.55));
            const m = 1.0 - t * t * (3.0 - 2.0 * t);
            if (m > fMask) fMask = m;
          }
        }
        nonFaceGain[y * w + x] = 1.0 - fMask * 0.60;
      }
    }
  }

  const lumAt = (buf, i) => 0.2126 * buf[i * 3] + 0.7152 * buf[i * 3 + 1] + 0.0722 * buf[i * 3 + 2];
  const smooth = (e0, e1, v) => {
    const t = Math.max(0, Math.min(1, (v - e0) / (e1 - e0)));
    return t * t * (3.0 - 2.0 * t);
  };

  // Separable Gaussian PSF (sigma = radius / 2, truncated at +-radius) on a float RGB buffer
  const gaussBlur = (buf, radius) => {
    const r = Math.max(1, Math.ceil(radius));
    const sigma = Math.max(0.5, radius * 0.5);
    const kernel = new Float32Array(r * 2 + 1);
    let ks = 0;
    for (let k = -r; k <= r; k++) {
      const v = Math.exp(-(k * k) / (2 * sigma * sigma));
      kernel[k + r] = v;
      ks += v;
    }
    for (let k = 0; k < kernel.length; k++) kernel[k] /= ks;

    const tmp = new Float32Array(n * 3);
    const out = new Float32Array(n * 3);
    for (let y = 0; y < h; y++) {
      for (let x = 0; x < w; x++) {
        let sr = 0, sg = 0, sb = 0;
        for (let k = -r; k <= r; k++) {
          const sp = (y * w + Math.max(0, Math.min(w - 1, x + k))) * 3;
          const kw = kernel[k + r];
          sr += buf[sp] * kw; sg += buf[sp + 1] * kw; sb += buf[sp + 2] * kw;
        }
        const dp = (y * w + x) * 3;
        tmp[dp] = sr; tmp[dp + 1] = sg; tmp[dp + 2] = sb;
      }
    }
    for (let y = 0; y < h; y++) {
      for (let x = 0; x < w; x++) {
        let sr = 0, sg = 0, sb = 0;
        for (let k = -r; k <= r; k++) {
          const sp = (Math.max(0, Math.min(h - 1, y + k)) * w + x) * 3;
          const kw = kernel[k + r];
          sr += tmp[sp] * kw; sg += tmp[sp + 1] * kw; sb += tmp[sp + 2] * kw;
        }
        const dp = (y * w + x) * 3;
        out[dp] = sr; out[dp + 1] = sg; out[dp + 2] = sb;
      }
    }
    return out;
  };

  const edgeMap = (buf) => {
    const edges = new Float32Array(n);
    for (let y = 0; y < h; y++) {
      const yT = Math.max(0, y - 1) * w;
      const yB = Math.min(h - 1, y + 1) * w;
      for (let x = 0; x < w; x++) {
        const xL = Math.max(0, x - 1);
        const xR = Math.min(w - 1, x + 1);
        const grad = Math.hypot(
          lumAt(buf, y * w + xR) - lumAt(buf, y * w + xL),
          lumAt(buf, yB + x) - lumAt(buf, yT + x)
        ) * 2.0;
        edges[y * w + x] = smooth(0.010, 0.08, grad);
      }
    }
    return edges;
  };

  // One iterative deconvolution step: est += gain * gate * clamp(obs - PSF * est, +-0.22)
  let lastEdges = null;
  const deconvStep = (est, radius, gain) => {
    const reblurred = gaussBlur(est, radius);
    const edges = edgeMap(est);
    lastEdges = edges;
    const next = new Float32Array(n * 3);
    for (let i = 0, b = 0; i < n; i++, b += 3) {
      const gate = edges[i] * nonFaceGain[i] * gain;
      const hiDamp = Math.max(0, Math.min(1, 1 - (lumAt(est, i) - 0.72) / 0.22));
      for (let c = 0; c < 3; c++) {
        let d = Math.max(-DECONV_CLAMP, Math.min(DECONV_CLAMP, obs[b + c] - reblurred[b + c]));
        if (d > 0) d *= hiDamp;
        next[b + c] = Math.max(0, Math.min(1, est[b + c] + d * gate));
      }
    }
    return next;
  };

  let est = obs;
  for (const pass of DECONV_PASSES) {
    est = deconvStep(est, pass.radius, pass.gain);
  }

  const gammaExp = 1.0 - autoLift * 0.34;
  for (let i = 0, p = 0, b = 0; i < n; i++, p += 4, b += 3) {
    let outR = est[b];
    let outG = est[b + 1];
    let outB = est[b + 2];

    if (autoLift > 0.005) {
      const yVal = Math.max(0.0005, 0.2126 * outR + 0.7152 * outG + 0.0722 * outB);
      const lifted = Math.pow(yVal, gammaExp) + Math.pow(Math.max(0, 1 - yVal * 1.15), 1.9) * autoLift * 0.22;
      const sc = Math.max(1, Math.min(2.15, Math.min(0.96, lifted) / yVal));
      outR *= sc;
      outG *= sc;
      outB *= sc;
    }

    if (skinBrighten) {
      const cb = 0.5 - 0.168736 * outR - 0.331264 * outG + 0.5 * outB;
      const cr = 0.5 + 0.5 * outR - 0.418688 * outG - 0.081312 * outB;
      const ySkin = 0.2126 * outR + 0.7152 * outG + 0.0722 * outB;
      const crMask = smooth(0.505, 0.538, cr) * (1.0 - smooth(0.675, 0.715, cr));
      const cbMask = smooth(0.290, 0.322, cb) * (1.0 - smooth(0.482, 0.515, cb));
      const lumMask = smooth(0.08, 0.20, ySkin) * (1.0 - smooth(0.74, 0.93, ySkin));
      const fBoost = nonFaceGain[i] < 0.99 ? 1.35 : 1.0;
      const skinW = Math.min(1.0, crMask * cbMask * lumMask * fBoost);
      if (skinW > 0.01) {
        const hiSafe = 1.0 - smooth(0.70, 0.92, ySkin);
        const lift = 0.085 * Math.pow(Math.max(ySkin, 0.02), 0.62) * hiSafe * skinW;
        outR = Math.min(1, outR + lift * 1.06);
        outG = Math.min(1, outG + lift * 1.01);
        outB = Math.min(1, outB + lift * 0.94);
      }
    }

    const contrastBoost = 1.0 + 0.06 * (0.20 + 0.80 * lastEdges[i]) * nonFaceGain[i];
    outR = Math.max(0, Math.min(1, (outR - 0.5) * contrastBoost + 0.5));
    outG = Math.max(0, Math.min(1, (outG - 0.5) * contrastBoost + 0.5));
    outB = Math.max(0, Math.min(1, (outB - 0.5) * contrastBoost + 0.5));

    dst[p] = Math.round(softCompressHighlight(outR) * 255);
    dst[p + 1] = Math.round(softCompressHighlight(outG) * 255);
    dst[p + 2] = Math.round(softCompressHighlight(outB) * 255);
    dst[p + 3] = 255;
  }

  ctx.putImageData(imgData, 0, 0);
  return outCanvas;
}

/**
 * 2-pass iterative multi-scale deconvolution (1.6px PSF @ 0.95, 3.8px PSF @ 0.65, residual clamp
 * +-0.22) gated by smoothstep(0.010, 0.08) edge mask with 40% gain inside faces, followed by a
 * subtle 1.06 edge-preserving contrast boost + dark-selfie recovery (<0.42 luma).
 */
export function applySmartFrameClarityAndTone(sourceCanvas, { faceBoxes = [], skinBrighten = true } = {}) {
  const toneStats = computeDarkSelfieLift(sourceCanvas, faceBoxes);

  try {
    const glOut = runClarityWebGL(sourceCanvas, faceBoxes, toneStats.autoLift, skinBrighten);
    if (glOut) {
      return { canvas: glOut, ...toneStats, wasBrightened: toneStats.wasBrightened || skinBrighten };
    }
  } catch (err) {
    console.warn('[Clarix] Smart clarity fallback:', err);
  }

  const cpuOut = runClarityCanvas2DFallback(sourceCanvas, faceBoxes, toneStats.autoLift, skinBrighten);
  return { canvas: cpuOut, ...toneStats, wasBrightened: toneStats.wasBrightened || skinBrighten };
}
