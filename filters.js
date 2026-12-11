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
// Smart HD Full-Frame Multi-Scale Edge-Aware Clarity + Dark Selfie Tone Recovery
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
    // Wide, gentle feather so jawline shadow, neck & shirt collar transition smoothly with zero blurry ring
    return 1.0 - smoothstep(0.42, 1.20, r);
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

    // 1. Face exclusion mask so already-restored portraits don't get over-sharpened
    float fMask = max(
      faceEllipseMask(vUv, uFace0),
      max(faceEllipseMask(vUv, uFace1), faceEllipseMask(vUv, uFace2))
    );

    // 2. Sobel 3x3 gradient edge detector (protects smooth blurred backgrounds from noise)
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
    float edgeMag = sqrt(gx * gx + gy * gy);
    float edgeMask = smoothstep(0.032, 0.155, edgeMag);

    // 3. Fine deconvolution-style sharpening (radius ~1.2px)
    vec2 r1 = uTexel * 1.2;
    vec3 fineBlur = (
      center * 4.0 +
      texture2D(uTex, clamp(vUv + vec2(-r1.x, 0.0), 0.0, 1.0)).rgb * 2.0 +
      texture2D(uTex, clamp(vUv + vec2( r1.x, 0.0), 0.0, 1.0)).rgb * 2.0 +
      texture2D(uTex, clamp(vUv + vec2(0.0, -r1.y), 0.0, 1.0)).rgb * 2.0 +
      texture2D(uTex, clamp(vUv + vec2(0.0,  r1.y), 0.0, 1.0)).rgb * 2.0 +
      texture2D(uTex, clamp(vUv + vec2(-r1.x, -r1.y), 0.0, 1.0)).rgb +
      texture2D(uTex, clamp(vUv + vec2( r1.x, -r1.y), 0.0, 1.0)).rgb +
      texture2D(uTex, clamp(vUv + vec2(-r1.x,  r1.y), 0.0, 1.0)).rgb +
      texture2D(uTex, clamp(vUv + vec2( r1.x,  r1.y), 0.0, 1.0)).rgb
    ) / 16.0;

    // 4. Mid-scale local micro-contrast (radius ~3.0px for fabric weaves, collars, ties & buildings)
    vec2 r3 = uTexel * 3.0;
    vec2 r3d = uTexel * 2.12;
    vec3 midBlur = (
      center * 2.0 +
      texture2D(uTex, clamp(vUv + vec2(-r3.x, 0.0), 0.0, 1.0)).rgb +
      texture2D(uTex, clamp(vUv + vec2( r3.x, 0.0), 0.0, 1.0)).rgb +
      texture2D(uTex, clamp(vUv + vec2(0.0, -r3.y), 0.0, 1.0)).rgb +
      texture2D(uTex, clamp(vUv + vec2(0.0,  r3.y), 0.0, 1.0)).rgb +
      texture2D(uTex, clamp(vUv + vec2(-r3d.x, -r3d.y), 0.0, 1.0)).rgb +
      texture2D(uTex, clamp(vUv + vec2( r3d.x, -r3d.y), 0.0, 1.0)).rgb +
      texture2D(uTex, clamp(vUv + vec2(-r3d.x,  r3d.y), 0.0, 1.0)).rgb +
      texture2D(uTex, clamp(vUv + vec2( r3d.x,  r3d.y), 0.0, 1.0)).rgb
    ) / 10.0;

    // Gentle clarity floor (0.38) inside inner face with smooth feather so neck, jaw & collar stay crisp
    float nonFaceGain = mix(1.0, 0.38, fMask);
    float hiDamp = 1.0 - smoothstep(0.76, 0.96, cLuma);

    vec3 fineDetail = clamp(center - fineBlur, vec3(-0.14), vec3(0.14));
    vec3 midDetail = clamp(center - midBlur, vec3(-0.10), vec3(0.10));

    vec3 finePos = max(fineDetail, vec3(0.0)) * hiDamp;
    vec3 fineNeg = min(fineDetail, vec3(0.0));
    vec3 midPos = max(midDetail, vec3(0.0)) * hiDamp;
    vec3 midNeg = min(midDetail, vec3(0.0));

    float fineAmount = 1.18 * edgeMask * nonFaceGain;
    float midAmount = 0.56 * (0.30 + 0.70 * edgeMask) * nonFaceGain;

    vec3 col = clamp(
      center + (finePos + fineNeg) * fineAmount + (midPos + midNeg) * midAmount,
      0.0,
      1.0
    );

    // 5. Automatic Low-Light / Dark Selfie Tone Recovery (luminance-preserving lift, zero highlight blowout)
    if (uAutoLift > 0.005) {
      float y = max(0.0005, luma(col));
      float gammaExp = 1.0 - uAutoLift * 0.34;
      float liftedY = pow(y, gammaExp);
      float shadowBoost = pow(clamp(1.0 - y * 1.15, 0.0, 1.0), 1.9) * uAutoLift * 0.22;
      float targetY = min(0.96, liftedY + shadowBoost);
      float scale = clamp(targetY / y, 1.0, 2.15);
      col = col * scale;

      // Gentle saturation retention so lifted dark skin tones remain warm and natural
      float avg = (col.r + col.g + col.b) / 3.0;
      col = mix(vec3(avg), col, 1.0 + uAutoLift * 0.08);
    }

    col = clamp(compressHighlights(max(col, vec3(0.0))), 0.0, 1.0);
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
  // Inner face core inside the wider 1.75x head+neck crop so neck & shirt collar keep full clarity
  const cx = (box.x + box.size * 0.5) / width;
  const cy = (box.y + box.size * 0.43) / height;
  const rx = (box.size * 0.27) / width;
  const ry = (box.size * 0.30) / height;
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

  const vs = compileShader(gl, gl.VERTEX_SHADER, VERT_SHADER);
  const fs = compileShader(gl, gl.FRAGMENT_SHADER, CLARITY_FRAG_SHADER);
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
  const src = new Uint8ClampedArray(imgData.data);
  const dst = imgData.data;

  const packedFaces = faceBoxes.slice(0, 3).map((b) => ({
    cx: b.x + b.size * 0.5,
    cy: b.y + b.size * 0.43,
    rx: Math.max(1, b.size * 0.27),
    ry: Math.max(1, b.size * 0.30)
  }));

  const gammaExp = 1.0 - autoLift * 0.34;

  for (let y = 0; y < h; y++) {
    const yPrev = Math.max(0, y - 1) * w;
    const yCurr = y * w;
    const yNext = Math.min(h - 1, y + 1) * w;
    const yPrev3 = Math.max(0, y - 3) * w;
    const yNext3 = Math.min(h - 1, y + 3) * w;

    for (let x = 0; x < w; x++) {
      const idx = (yCurr + x) * 4;
      const xL = Math.max(0, x - 1);
      const xR = Math.min(w - 1, x + 1);
      const xL3 = Math.max(0, x - 3);
      const xR3 = Math.min(w - 1, x + 3);

      let fMask = 0;
      for (const fb of packedFaces) {
        const dx = (x - fb.cx) / fb.rx;
        const dy = (y - fb.cy) / fb.ry;
        const dist = Math.hypot(dx, dy);
        if (dist < 1.20) {
          const m = dist <= 0.42 ? 1 : (1.20 - dist) / 0.78;
          if (m > fMask) fMask = m;
        }
      }

      const r = src[idx] / 255;
      const g = src[idx + 1] / 255;
      const b = src[idx + 2] / 255;
      const cLuma = 0.2126 * r + 0.7152 * g + 0.0722 * b;

      const iL = (yCurr + xL) * 4;
      const iR = (yCurr + xR) * 4;
      const iT = (yPrev + x) * 4;
      const iB = (yNext + x) * 4;

      const lumL = (0.2126 * src[iL] + 0.7152 * src[iL + 1] + 0.0722 * src[iL + 2]) / 255;
      const lumR = (0.2126 * src[iR] + 0.7152 * src[iR + 1] + 0.0722 * src[iR + 2]) / 255;
      const lumT = (0.2126 * src[iT] + 0.7152 * src[iT + 1] + 0.0722 * src[iT + 2]) / 255;
      const lumB = (0.2126 * src[iB] + 0.7152 * src[iB + 1] + 0.0722 * src[iB + 2]) / 255;

      const edgeMag = Math.hypot(lumR - lumL, lumB - lumT) * 2.0;
      const edgeMask = Math.max(0, Math.min(1, (edgeMag - 0.032) / 0.123));

      const fineR = (src[iL] + src[iR] + src[iT] + src[iB]) / 1020;
      const fineG = (src[iL + 1] + src[iR + 1] + src[iT + 1] + src[iB + 1]) / 1020;
      const fineB = (src[iL + 2] + src[iR + 2] + src[iT + 2] + src[iB + 2]) / 1020;

      const iL3 = (yCurr + xL3) * 4;
      const iR3 = (yCurr + xR3) * 4;
      const iT3 = (yPrev3 + x) * 4;
      const iB3 = (yNext3 + x) * 4;
      const midR = (src[iL3] + src[iR3] + src[iT3] + src[iB3]) / 1020;
      const midG = (src[iL3 + 1] + src[iR3 + 1] + src[iT3 + 1] + src[iB3 + 1]) / 1020;
      const midB = (src[iL3 + 2] + src[iR3 + 2] + src[iT3 + 2] + src[iB3 + 2]) / 1020;

      const nonFaceGain = 1.0 - fMask * 0.62;
      const hiDamp = Math.max(0, Math.min(1, 1 - (cLuma - 0.76) / 0.2));
      const fineAmt = 1.05 * edgeMask * nonFaceGain;
      const midAmt = 0.50 * (0.3 + 0.7 * edgeMask) * nonFaceGain;

      const applyD = (d, amt) => (d > 0 ? d * hiDamp : d) * amt;
      let outR = Math.max(0, Math.min(1, r + applyD(Math.max(-0.14, Math.min(0.14, r - fineR)), fineAmt) + applyD(Math.max(-0.1, Math.min(0.1, r - midR)), midAmt)));
      let outG = Math.max(0, Math.min(1, g + applyD(Math.max(-0.14, Math.min(0.14, g - fineG)), fineAmt) + applyD(Math.max(-0.1, Math.min(0.1, g - midG)), midAmt)));
      let outB = Math.max(0, Math.min(1, b + applyD(Math.max(-0.14, Math.min(0.14, b - fineB)), fineAmt) + applyD(Math.max(-0.1, Math.min(0.1, b - midB)), midAmt)));

      if (autoLift > 0.005) {
        const yVal = Math.max(0.0005, 0.2126 * outR + 0.7152 * outG + 0.0722 * outB);
        const lifted = Math.pow(yVal, gammaExp) + Math.pow(Math.max(0, 1 - yVal * 1.15), 1.9) * autoLift * 0.22;
        const sc = Math.max(1, Math.min(2.15, Math.min(0.96, lifted) / yVal));
        outR *= sc;
        outG *= sc;
        outB *= sc;
      }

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
 * Full-frame multi-scale edge-aware clarity + automatic dark selfie tone recovery.
 * Sharpens clothing, collars, ties, hair strands & objects while protecting smooth
 * backgrounds and already-restored faces, and naturally brightens low-light selfies (<0.42 luma).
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
