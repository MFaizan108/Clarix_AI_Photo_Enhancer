/**
 * Built-in offline low-res & blurry sample photo generators.
 * Renders rich photographic-style scenes locally and realistically degrades them
 * (soft blur + low resolution + subtle noise/haze) so users can test Clarix in 1 click
 * with zero broken external links or CORS issues.
 */

function addSubtleGrainAndHaze(canvas, grainAmount = 9) {
  const ctx = canvas.getContext('2d', { willReadFrequently: true });
  const img = ctx.getImageData(0, 0, canvas.width, canvas.height);
  const d = img.data;
  let seed = 1337;
  const rand = () => {
    seed = (seed * 16807) % 2147483647;
    return (seed - 1) / 2147483646;
  };
  for (let i = 0; i < d.length; i += 4) {
    const n = (rand() - 0.5) * 2 * grainAmount;
    // Slightly compress contrast + add mild vintage warm-haze cast so Color & Upscale both shine
    d[i] = Math.max(0, Math.min(255, d[i] * 0.88 + 18 + n));
    d[i + 1] = Math.max(0, Math.min(255, d[i + 1] * 0.86 + 16 + n));
    d[i + 2] = Math.max(0, Math.min(255, d[i + 2] * 0.82 + 22 + n));
  }
  ctx.putImageData(img, 0, 0);
}

function degradeToLowResBlurry(hiResCanvas, outW, outH, blurPx = 1.7, grain = 8) {
  const out = document.createElement('canvas');
  out.width = outW;
  out.height = outH;
  const ctx = out.getContext('2d');
  ctx.imageSmoothingEnabled = true;
  ctx.imageSmoothingQuality = 'medium';
  if ('filter' in ctx) {
    ctx.filter = `blur(${blurPx}px)`;
  }
  ctx.drawImage(hiResCanvas, 0, 0, outW, outH);
  if ('filter' in ctx) {
    ctx.filter = 'none';
  }
  addSubtleGrainAndHaze(out, grain);
  hiResCanvas.width = 0;
  hiResCanvas.height = 0;
  return out;
}

/**
 * Sample 1: Soft-lit Studio Portrait (rendered at 480x600 -> degraded to 240x300 blurry)
 */
function buildPortraitSample() {
  const w = 480;
  const h = 600;
  const c = document.createElement('canvas');
  c.width = w;
  c.height = h;
  const ctx = c.getContext('2d');

  // Rich warm-cool twilight studio bokeh backdrop
  const bg = ctx.createLinearGradient(0, 0, w, h);
  bg.addColorStop(0, '#1C2237');
  bg.addColorStop(0.55, '#2E263D');
  bg.addColorStop(1, '#1A1B2E');
  ctx.fillStyle = bg;
  ctx.fillRect(0, 0, w, h);

  // Golden & cyan studio bokeh circles
  const bokeh = [
    [90, 120, 72, 'rgba(251, 191, 36, 0.16)'],
    [395, 110, 88, 'rgba(56, 189, 248, 0.15)'],
    [410, 310, 62, 'rgba(244, 114, 182, 0.14)'],
    [70, 350, 58, 'rgba(129, 140, 248, 0.16)']
  ];
  for (const [bx, by, br, color] of bokeh) {
    const g = ctx.createRadialGradient(bx, by, 4, bx, by, br);
    g.addColorStop(0, color);
    g.addColorStop(1, 'rgba(0,0,0,0)');
    ctx.fillStyle = g;
    ctx.beginPath();
    ctx.arc(bx, by, br, 0, Math.PI * 2);
    ctx.fill();
  }

  // Hair back silhouette
  ctx.fillStyle = '#1F1412';
  ctx.beginPath();
  ctx.ellipse(240, 248, 124, 148, 0, 0, Math.PI * 2);
  ctx.fill();

  // Shoulders & tailored dark indigo jacket
  const jacketGrad = ctx.createLinearGradient(110, 420, 370, 600);
  jacketGrad.addColorStop(0, '#27324F');
  jacketGrad.addColorStop(1, '#111827');
  ctx.fillStyle = jacketGrad;
  ctx.beginPath();
  ctx.moveTo(64, 600);
  ctx.quadraticCurveTo(96, 448, 185, 426);
  ctx.lineTo(295, 426);
  ctx.quadraticCurveTo(384, 448, 416, 600);
  ctx.closePath();
  ctx.fill();

  // Cream collar / shirt V-neck
  ctx.fillStyle = '#E7D8C9';
  ctx.beginPath();
  ctx.moveTo(192, 428);
  ctx.lineTo(240, 514);
  ctx.lineTo(288, 428);
  ctx.closePath();
  ctx.fill();

  // Neck with soft chin shadow
  const neckGrad = ctx.createLinearGradient(240, 355, 240, 455);
  neckGrad.addColorStop(0, '#B97B5C');
  neckGrad.addColorStop(0.45, '#DDA281');
  neckGrad.addColorStop(1, '#CC8E6D');
  ctx.fillStyle = neckGrad;
  ctx.beginPath();
  ctx.roundRect(202, 358, 76, 86, 28);
  ctx.fill();

  // Ears
  ctx.fillStyle = '#D59876';
  ctx.beginPath();
  ctx.ellipse(144, 272, 16, 28, -0.1, 0, Math.PI * 2);
  ctx.ellipse(336, 272, 16, 28, 0.1, 0, Math.PI * 2);
  ctx.fill();

  // Sculpted face oval with warm key light & cool rim light
  const skinGrad = ctx.createRadialGradient(222, 232, 18, 240, 266, 134);
  skinGrad.addColorStop(0, '#F5C9AC');
  skinGrad.addColorStop(0.55, '#E4AB89');
  skinGrad.addColorStop(0.88, '#C88967');
  skinGrad.addColorStop(1, '#A96D50');
  ctx.fillStyle = skinGrad;
  ctx.beginPath();
  ctx.moveTo(148, 244);
  ctx.bezierCurveTo(148, 152, 332, 152, 332, 244);
  ctx.bezierCurveTo(332, 326, 288, 386, 240, 388);
  ctx.bezierCurveTo(192, 386, 148, 326, 148, 244);
  ctx.closePath();
  ctx.fill();

  // Soft cheek blush
  for (const cx of [186, 294]) {
    const blush = ctx.createRadialGradient(cx, 296, 4, cx, 296, 32);
    blush.addColorStop(0, 'rgba(219, 108, 105, 0.24)');
    blush.addColorStop(1, 'rgba(219, 108, 105, 0)');
    ctx.fillStyle = blush;
    ctx.beginPath();
    ctx.arc(cx, 296, 32, 0, Math.PI * 2);
    ctx.fill();
  }

  // Eyes (whites, detailed hazel-blue iris, pupil, eyelids, specular catchlights)
  for (const side of [-1, 1]) {
    const ex = 240 + side * 44;
    const ey = 256;

    // Socket shadow
    const sock = ctx.createRadialGradient(ex, ey - 3, 6, ex, ey, 28);
    sock.addColorStop(0, 'rgba(92, 54, 42, 0.25)');
    sock.addColorStop(1, 'rgba(92, 54, 42, 0)');
    ctx.fillStyle = sock;
    ctx.beginPath();
    ctx.arc(ex, ey, 28, 0, Math.PI * 2);
    ctx.fill();

    // Sclera
    ctx.fillStyle = '#F6F4F0';
    ctx.beginPath();
    ctx.ellipse(ex, ey, 21, 12, side * -0.04, 0, Math.PI * 2);
    ctx.fill();

    // Iris
    const irisGrad = ctx.createRadialGradient(ex, ey, 2, ex, ey, 10.5);
    irisGrad.addColorStop(0, '#4E7A74');
    irisGrad.addColorStop(0.7, '#2F484C');
    irisGrad.addColorStop(1, '#1A2429');
    ctx.fillStyle = irisGrad;
    ctx.beginPath();
    ctx.arc(ex, ey, 10.5, 0, Math.PI * 2);
    ctx.fill();

    // Pupil + catchlight
    ctx.fillStyle = '#0F1318';
    ctx.beginPath();
    ctx.arc(ex, ey, 4.8, 0, Math.PI * 2);
    ctx.fill();

    ctx.fillStyle = '#FFFFFF';
    ctx.beginPath();
    ctx.arc(ex - 3.5, ey - 3.2, 2.5, 0, Math.PI * 2);
    ctx.fill();

    // Upper lash line & crease
    ctx.strokeStyle = '#241815';
    ctx.lineWidth = 3.2;
    ctx.beginPath();
    ctx.moveTo(ex - 22, ey + 1);
    ctx.quadraticCurveTo(ex, ey - 15, ex + 22, ey + 1);
    ctx.stroke();

    // Eyebrows
    ctx.strokeStyle = '#2E1E19';
    ctx.lineWidth = 5.5;
    ctx.lineCap = 'round';
    ctx.beginPath();
    ctx.moveTo(ex - 24 * side, ey - 22);
    ctx.quadraticCurveTo(ex + 2 * side, ey - 32, ex + 26 * side, ey - 20);
    ctx.stroke();
  }

  // Nose bridge & soft highlight
  ctx.strokeStyle = 'rgba(138, 86, 62, 0.45)';
  ctx.lineWidth = 2.6;
  ctx.beginPath();
  ctx.moveTo(234, 260);
  ctx.quadraticCurveTo(230, 294, 228, 305);
  ctx.quadraticCurveTo(240, 314, 252, 305);
  ctx.stroke();

  ctx.fillStyle = 'rgba(255, 236, 220, 0.45)';
  ctx.beginPath();
  ctx.ellipse(240, 286, 4.5, 16, 0, 0, Math.PI * 2);
  ctx.fill();

  // Natural lips
  ctx.fillStyle = '#B8625D';
  ctx.beginPath();
  ctx.moveTo(208, 338);
  ctx.quadraticCurveTo(226, 328, 240, 334);
  ctx.quadraticCurveTo(254, 328, 272, 338);
  ctx.quadraticCurveTo(240, 358, 208, 338);
  ctx.closePath();
  ctx.fill();

  ctx.strokeStyle = 'rgba(90, 34, 34, 0.55)';
  ctx.lineWidth = 1.6;
  ctx.beginPath();
  ctx.moveTo(210, 338);
  ctx.quadraticCurveTo(240, 343, 270, 338);
  ctx.stroke();

  // Swept textured hair crown & strands
  const hairGrad = ctx.createLinearGradient(130, 100, 350, 290);
  hairGrad.addColorStop(0, '#3D271E');
  hairGrad.addColorStop(0.5, '#251713');
  hairGrad.addColorStop(1, '#160E0C');
  ctx.fillStyle = hairGrad;
  ctx.beginPath();
  ctx.moveTo(132, 266);
  ctx.bezierCurveTo(118, 152, 184, 102, 252, 108);
  ctx.bezierCurveTo(324, 114, 362, 168, 348, 268);
  ctx.quadraticCurveTo(334, 198, 296, 178);
  ctx.quadraticCurveTo(234, 156, 178, 194);
  ctx.quadraticCurveTo(148, 214, 132, 266);
  ctx.closePath();
  ctx.fill();

  // Fine hair highlights
  ctx.strokeStyle = 'rgba(186, 138, 108, 0.25)';
  ctx.lineWidth = 2;
  for (let i = 0; i < 9; i++) {
    ctx.beginPath();
    ctx.moveTo(165 + i * 18, 132 + (i % 3) * 8);
    ctx.quadraticCurveTo(225 + i * 9, 150, 144 + i * 24, 195 + (i % 2) * 14);
    ctx.stroke();
  }

  return degradeToLowResBlurry(c, 240, 300, 1.85, 8);
}

/**
 * Sample 2: Neon Harbor Skyline & Architecture (rendered at 560x420 -> degraded to 280x210)
 * Rich high-frequency geometric windows, cables, and signage where 4x upscaling shines dramatically.
 */
function buildCitySample() {
  const w = 560;
  const h = 420;
  const c = document.createElement('canvas');
  c.width = w;
  c.height = h;
  const ctx = c.getContext('2d');

  // Twilight sky
  const sky = ctx.createLinearGradient(0, 0, 0, 275);
  sky.addColorStop(0, '#0B1228');
  sky.addColorStop(0.5, '#1D2547');
  sky.addColorStop(0.85, '#4A315A');
  sky.addColorStop(1, '#A95C5C');
  ctx.fillStyle = sky;
  ctx.fillRect(0, 0, w, 275);

  // Crisp stars & moon
  ctx.fillStyle = 'rgba(255,255,255,0.75)';
  const stars = [[42, 38], [112, 26], [190, 52], [312, 34], [430, 44], [510, 28], [260, 74]];
  for (const [sx, sy] of stars) {
    ctx.beginPath();
    ctx.arc(sx, sy, 1.5, 0, Math.PI * 2);
    ctx.fill();
  }
  ctx.fillStyle = '#FEF3C7';
  ctx.beginPath();
  ctx.arc(468, 72, 18, 0, Math.PI * 2);
  ctx.fill();

  // Suspension bridge in midground
  ctx.strokeStyle = '#334155';
  ctx.lineWidth = 4;
  ctx.beginPath();
  ctx.moveTo(0, 246);
  ctx.lineTo(w, 246);
  ctx.stroke();

  // Bridge towers & fine cables
  for (const tx of [140, 420]) {
    ctx.fillStyle = '#3B4866';
    ctx.fillRect(tx - 6, 148, 12, 126);
    ctx.strokeStyle = 'rgba(148, 163, 184, 0.55)';
    ctx.lineWidth = 1.4;
    for (let k = -5; k <= 5; k++) {
      ctx.beginPath();
      ctx.moveTo(tx, 156);
      ctx.lineTo(tx + k * 24, 246);
      ctx.stroke();
    }
  }

  // Detailed skyscrapers with crisp lit window grids
  const buildings = [
    { x: 14, y: 128, w: 68, h: 147, col: '#131B2E', accent: '#38BDF8' },
    { x: 88, y: 84, w: 76, h: 191, col: '#172038', accent: '#FBBF24' },
    { x: 172, y: 112, w: 62, h: 163, col: '#111827', accent: '#F472B6' },
    { x: 242, y: 58, w: 84, h: 217, col: '#19233D', accent: '#22D3EE' },
    { x: 334, y: 102, w: 72, h: 173, col: '#141D32', accent: '#FBBF24' },
    { x: 414, y: 122, w: 64, h: 153, col: '#10172A', accent: '#A78BFA' },
    { x: 484, y: 96, w: 66, h: 179, col: '#182138', accent: '#34D399' }
  ];

  let wSeed = 42;
  const wRand = () => {
    wSeed = (wSeed * 16807) % 2147483647;
    return (wSeed - 1) / 2147483646;
  };

  for (const b of buildings) {
    ctx.fillStyle = b.col;
    ctx.fillRect(b.x, b.y, b.w, b.h);
    // Spire
    ctx.fillStyle = '#475569';
    ctx.fillRect(b.x + b.w * 0.48, b.y - 22, 3, 22);
    // Roof neon trim
    ctx.fillStyle = b.accent;
    ctx.fillRect(b.x, b.y, b.w, 3);

    // Fine window grid
    for (let wy = b.y + 10; wy < 266; wy += 11) {
      for (let wx = b.x + 6; wx < b.x + b.w - 8; wx += 10) {
        const lit = wRand();
        if (lit > 0.34) {
          ctx.fillStyle = lit > 0.78 ? '#FEF08A' : lit > 0.56 ? '#93C5FD' : '#FDBA74';
          ctx.fillRect(wx, wy, 5, 6);
        }
      }
    }
  }

  // Crisp glowing skyline sign "CLARIX BAY" to test edge/text sharpening
  ctx.fillStyle = '#0F172A';
  ctx.fillRect(248, 72, 72, 20);
  ctx.strokeStyle = '#22D3EE';
  ctx.lineWidth = 1.5;
  ctx.strokeRect(248, 72, 72, 20);
  ctx.fillStyle = '#E0F2FE';
  ctx.font = 'bold 11px sans-serif';
  ctx.textAlign = 'center';
  ctx.fillText('CLARIX', 284, 86);

  // Harbor water & shimmer reflections
  const water = ctx.createLinearGradient(0, 275, 0, h);
  water.addColorStop(0, '#16203A');
  water.addColorStop(1, '#070B16');
  ctx.fillStyle = water;
  ctx.fillRect(0, 275, w, h - 275);

  // Vertical neon reflections broken by horizontal ripples
  for (const b of buildings) {
    const rx = b.x + b.w * 0.5;
    for (let ry = 282; ry < h - 8; ry += 7) {
      const rw = (b.w * 0.55) * (1 - (ry - 275) / 210);
      ctx.fillStyle = b.accent;
      ctx.globalAlpha = 0.28 * (1 - (ry - 275) / 170);
      ctx.fillRect(rx - rw * 0.5 + Math.sin(ry * 0.35) * 6, ry, rw, 3);
    }
  }
  ctx.globalAlpha = 1;

  // Foreground promenade railing silhouettes
  ctx.fillStyle = '#0B0F19';
  ctx.fillRect(0, 386, w, 34);
  ctx.strokeStyle = '#334155';
  ctx.lineWidth = 2;
  ctx.beginPath();
  ctx.moveTo(0, 386);
  ctx.lineTo(w, 386);
  ctx.stroke();

  return degradeToLowResBlurry(c, 280, 210, 1.65, 10);
}

let cachedSamples = null;

export function getBuiltInSamples() {
  if (cachedSamples) return cachedSamples;

  const portraitCanvas = buildPortraitSample();
  const cityCanvas = buildCitySample();

  cachedSamples = {
    portrait: {
      name: 'vintage_portrait_sample.jpg',
      canvas: portraitCanvas,
      dataUrl: portraitCanvas.toDataURL('image/jpeg', 0.84)
    },
    city: {
      name: 'neon_harbor_sample.jpg',
      canvas: cityCanvas,
      dataUrl: cityCanvas.toDataURL('image/jpeg', 0.84)
    }
  };
  return cachedSamples;
}
