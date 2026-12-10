# Clarix On-Device ONNX Models

Clarix works **immediately out of the box** using verified Hugging Face CDN mirrors and caches downloaded models privately inside the user's browser (`Cache API`).

If you want to self-host or test completely offline, run one of the scripts in this directory:

### Windows (PowerShell)
```powershell
# Download Real-ESRGAN x4v3 (~4.6 MB)
.\models\download_models.ps1

# Optional: Also download GFPGAN v1.4 FP16 (~162 MB) for offline Face Enhance
.\models\download_models.ps1 -IncludeFaceModel
```

### macOS / Linux / Git Bash
```bash
chmod +x ./models/download_models.sh
./models/download_models.sh

# Optional: Include GFPGAN v1.4 FP16
./models/download_models.sh --include-face
```

### Deployment Size Notes
| Model | File | Size | Static Hosting Note |
| :--- | :--- | :--- | :--- |
| **HD Upscale (2x / 4x)** | `realesr-general-x4v3.onnx` | ~4.64 MB | Fits cleanly inside Cloudflare Pages (25 MB), Vercel, and GitHub Pages (100 MB) limits. |
| **Face Enhance (Lazy)** | `gfpgan_1.4_w16.onnx` | ~162.4 MB | Exceeds GitHub (100 MB) & Cloudflare Pages (25 MB) per-file limits; recommended to leave on Hugging Face CDN fallback (automatic). |
