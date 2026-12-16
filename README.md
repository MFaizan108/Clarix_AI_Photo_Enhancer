Website Link : https://clarix.faizansoft.site/

# Clarix — AI Photo Enhancer

A complete, production-ready, **100% client-side AI Photo Enhancer** powered by **ONNX Runtime Web** (`WebGPU` with automatic `WASM` fallback) and **WebGL**. Zero backend servers, zero API costs, and zero photo uploads—everything runs privately inside the user's browser.

## Features

- **HD Upscale & Unblur (2× / 4×):** Runs `realesr-general-x4v3.onnx` (~4.6 MB) using overlap-feathered tiled inference (`256×256` tiles with `16px` overlap, auto-reduced on mobile) so even low-memory phones upscale smoothly without crashing.
- **Face & Portrait Enhance (Remini-Style):** Lazy-loads `gfpgan_1.4_w16.onnx` (FP16 browser-optimized GFPGAN v1.4) only when requested, with smart portrait face framing, feathered compositing, and optional 2× background upscaling.
- **Instant Color, Denoise & Sharpen (<1s Offline):** Custom WebGL fragment shader (with Canvas2D fallback) featuring 5×5 edge-preserving bilateral denoise, auto white balance, adaptive levels, shadow recovery, vibrance, and clarity sharpening.
- **Memory & Mobile Safety Guard:** Automatically downscales oversized images (`>1024px` desktop / `>768px` mobile) before neural inference, streams download/tile progress in real time, and calls `tensor.dispose()` after every tile.
- **Interactive Studio Comparison:** Smooth Before/After vertical split slider (mouse, touch, keyboard), real-time 0–100% Enhancement Strength blend, zoom (up to 6×) & pan inspection, and Hold-for-Original toggle.
- **PWA & Export Ready:** Installable on Android Chrome / desktop via `manifest.json` + `sw.js`, lossless PNG or 95% JPG export (`<name>_clarix_hd`), and mobile Web Share API support.

## Run Locally

Because the app uses ES Modules (`type="module"`), Service Workers, and `fetch`, serve the folder with any local static server (do not open `index.html` via `file://`):

```powershell
# Option 1: Node.js (zero install)
npx serve .

# Option 2: Python 3
python -m http.server 8080

# Option 3: VS Code Live Server extension -> Right-click index.html -> "Open with Live Server"
```

Then open `http://localhost:3000` (or `:8080`) in Chrome, Edge, or Safari.

### Optional: Pre-download Local Models
Clarix automatically fetches models from verified Hugging Face CDN mirrors and caches them locally in your browser. To keep local copies in `models/`:

```powershell
.\models\download_models.ps1
```

## Deploy Free (Zero Build Step)

All paths are strictly relative (`./`), so Clarix deploys cleanly anywhere—even under GitHub Pages subpaths:

- **Cloudflare Pages:** Connect your repo (or drag-and-drop the folder in **Workers & Pages → Create → Pages → Direct Upload**). Build command: *(leave empty)*, Output directory: `.`
- **Vercel:** Run `npx vercel --prod` in this directory (Framework Preset: `Other`, Build Command: *(none)*, Output Directory: `.`).
- **GitHub Pages:** Push to GitHub → **Settings → Pages → Deploy from a branch** → select `main` and `/ (root)`.
