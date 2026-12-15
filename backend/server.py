"""
Clarix AI Photo Enhancer — Full-Precision Hybrid Python Backend
Optimized for Ubuntu Linux (Oracle Cloud Ampere A1 4 OCPU / 24 GB RAM) & CUDA GPUs.

Provides:
  - GET  /api/health   -> instant readiness & hardware status check
  - POST /api/enhance  -> Real-ESRGAN full-frame deblur/super-resolution +
                          GFPGAN v1.4 landmark-aligned face restoration +
                          LAB skin-tone & low-light natural brightening
"""

from __future__ import annotations

import asyncio
import gc
import io
import logging
import os
import sys
import threading
import time
import types
import urllib.request
from pathlib import Path
from typing import Optional, Tuple

import cv2
import numpy as np
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import Response
from PIL import Image, ImageOps

# ---------------------------------------------------------------------------
# Compatibility shim for basicsr on torchvision >= 0.17 / PyTorch 2.x
# ---------------------------------------------------------------------------
try:
    import torchvision.transforms.functional as _tvf

    if "torchvision.transforms.functional_tensor" not in sys.modules:
        _ft_mod = types.ModuleType("torchvision.transforms.functional_tensor")
        _ft_mod.rgb_to_grayscale = _tvf.rgb_to_grayscale
        sys.modules["torchvision.transforms.functional_tensor"] = _ft_mod
except Exception:
    pass

import torch

# Tune PyTorch CPU threading for Oracle Cloud Ampere A1 (4 OCPU) or general Linux hosts
_CPU_THREADS = int(os.getenv("CLARIX_CPU_THREADS", str(min(4, os.cpu_count() or 4))))
torch.set_num_threads(max(1, _CPU_THREADS))
try:
    torch.set_num_interop_threads(1)
except Exception:
    pass

logging.basicConfig(
    level=os.getenv("CLARIX_LOG_LEVEL", "INFO"),
    format="[Clarix Backend] %(asctime)s %(levelname)s: %(message)s",
)
logger = logging.getLogger("clarix")

BASE_DIR = Path(__file__).resolve().parent
WEIGHTS_DIR = BASE_DIR / "weights"
WEIGHTS_DIR.mkdir(parents=True, exist_ok=True)

# Keep facexlib face-detection/parsing weights inside backend/weights/facexlib
os.environ.setdefault("FACEXLIB_CACHE_DIR", str(WEIGHTS_DIR / "facexlib"))

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
USE_HALF = DEVICE.type == "cuda"
MAX_UPLOAD_BYTES = int(os.getenv("CLARIX_MAX_UPLOAD_MB", "25")) * 1024 * 1024
MAX_CONCURRENT_JOBS = max(1, int(os.getenv("CLARIX_MAX_CONCURRENCY", "1")))
ESRGAN_VARIANT = os.getenv("CLARIX_ESRGAN_VARIANT", "x4plus").strip().lower()  # "x4plus" | "general"

WEIGHT_SPECS = {
    "RealESRGAN_x4plus.pth": [
        "https://github.com/xinntao/Real-ESRGAN/releases/download/v0.1.0/RealESRGAN_x4plus.pth",
    ],
    "realesr-general-x4v3.pth": [
        "https://github.com/xinntao/Real-ESRGAN/releases/download/v0.2.5.0/realesr-general-x4v3.pth",
    ],
    "realesr-general-wdn-x4v3.pth": [
        "https://github.com/xinntao/Real-ESRGAN/releases/download/v0.2.5.0/realesr-general-wdn-x4v3.pth",
    ],
    "GFPGANv1.4.pth": [
        "https://github.com/TencentARC/GFPGAN/releases/download/v1.3.0/GFPGANv1.4.pth",
    ],
}


def ensure_weight(filename: str) -> Path:
    """Ensure a model weight file exists in backend/weights/, downloading atomically if missing."""
    dest = WEIGHTS_DIR / filename
    if dest.exists() and dest.stat().st_size > 1_000_000:
        return dest

    urls = WEIGHT_SPECS.get(filename)
    if not urls:
        raise RuntimeError(f"Unknown model weight requested: {filename}")

    tmp_path = dest.with_suffix(dest.suffix + ".tmp")
    last_err: Optional[Exception] = None

    for url in urls:
        try:
            logger.info("Downloading %s from %s ...", filename, url)
            req = urllib.request.Request(url, headers={"User-Agent": "ClarixAI/1.0"})
            with urllib.request.urlopen(req, timeout=180) as resp, open(tmp_path, "wb") as out_f:
                while True:
                    chunk = resp.read(1024 * 512)
                    if not chunk:
                        break
                    out_f.write(chunk)

            if tmp_path.stat().st_size < 1_000_000:
                raise RuntimeError(f"Downloaded weight {filename} is unexpectedly small")

            tmp_path.replace(dest)
            logger.info("Saved %s (%.1f MB)", dest.name, dest.stat().st_size / (1024 * 1024))
            return dest
        except Exception as exc:
            last_err = exc
            logger.warning("Download attempt failed for %s: %s", filename, exc)
            if tmp_path.exists():
                try:
                    tmp_path.unlink()
                except OSError:
                    pass

    raise RuntimeError(f"Failed to download {filename}: {last_err}")


class ClarixModelManager:
    """Thread-safe lazy loader for Real-ESRGAN and GFPGAN v1.4 PyTorch pipelines."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._esrgan_x4plus = None
        self._esrgan_general = None
        self._gfpgan_x2 = None
        self._gfpgan_x4 = None

    def loaded_names(self) -> list[str]:
        names: list[str] = []
        if self._esrgan_x4plus is not None:
            names.append("RealESRGAN_x4plus")
        if self._esrgan_general is not None:
            names.append("realesr-general-x4v3")
        if self._gfpgan_x2 is not None or self._gfpgan_x4 is not None:
            names.append("GFPGANv1.4")
        return names

    def get_realesrgan(self, variant: Optional[str] = None):
        chosen = (variant or ESRGAN_VARIANT).lower()
        with self._lock:
            if chosen == "general":
                if self._esrgan_general is None:
                    from realesrgan import RealESRGANer
                    from realesrgan.archs.srvgg_arch import SRVGGNetCompact

                    model_path = ensure_weight("realesr-general-x4v3.pth")
                    wdn_path = ensure_weight("realesr-general-wdn-x4v3.pth")
                    model = SRVGGNetCompact(
                        num_in_ch=3,
                        num_out_ch=3,
                        num_feat=64,
                        num_conv=32,
                        upscale=4,
                        act_type="prelu",
                    )
                    self._esrgan_general = RealESRGANer(
                        scale=4,
                        model_path=[str(model_path), str(wdn_path)],
                        dni_weight=[0.5, 0.5],
                        model=model,
                        tile=256 if DEVICE.type == "cpu" else 400,
                        tile_pad=16,
                        pre_pad=0,
                        half=USE_HALF,
                        device=DEVICE,
                    )
                    logger.info("Loaded realesr-general-x4v3 on %s", DEVICE)
                return self._esrgan_general

            if self._esrgan_x4plus is None:
                from basicsr.archs.rrdbnet_arch import RRDBNet
                from realesrgan import RealESRGANer

                model_path = ensure_weight("RealESRGAN_x4plus.pth")
                model = RRDBNet(
                    num_in_ch=3,
                    num_out_ch=3,
                    num_feat=64,
                    num_block=23,
                    num_grow_ch=32,
                    scale=4,
                )
                self._esrgan_x4plus = RealESRGANer(
                    scale=4,
                    model_path=str(model_path),
                    model=model,
                    tile=256 if DEVICE.type == "cpu" else 512,
                    tile_pad=16,
                    pre_pad=0,
                    half=USE_HALF,
                    device=DEVICE,
                )
                logger.info("Loaded RealESRGAN_x4plus (tile=%d) on %s", 256 if DEVICE.type == "cpu" else 512, DEVICE)
            return self._esrgan_x4plus

    def get_gfpgan(self, upscale: int = 2, bg_upsampler=None):
        with self._lock:
            target_attr = "_gfpgan_x2" if upscale == 2 else "_gfpgan_x4"
            existing = getattr(self, target_attr)
            if existing is not None:
                if bg_upsampler is not None:
                    existing.bg_upsampler = bg_upsampler
                return existing

            from gfpgan import GFPGANer

            model_path = ensure_weight("GFPGANv1.4.pth")
            restorer = GFPGANer(
                model_path=str(model_path),
                upscale=upscale,
                arch="clean",
                channel_multiplier=2,
                bg_upsampler=bg_upsampler,
                device=DEVICE,
            )
            setattr(self, target_attr, restorer)
            logger.info("Loaded GFPGAN v1.4 (upscale=%dx) on %s", upscale, DEVICE)
            return restorer


MODELS = ClarixModelManager()
_INFERENCE_SEM: Optional[asyncio.Semaphore] = None


def _get_inference_sem() -> asyncio.Semaphore:
    global _INFERENCE_SEM
    if _INFERENCE_SEM is None:
        _INFERENCE_SEM = asyncio.Semaphore(MAX_CONCURRENT_JOBS)
    return _INFERENCE_SEM


# ---------------------------------------------------------------------------
# LAB Natural Skin & Low-Light Brightening (Highlight-Protected)
# ---------------------------------------------------------------------------
def _smoothstep(edge0: float, edge1: float, x: np.ndarray) -> np.ndarray:
    t = np.clip((x - edge0) / max(1e-6, edge1 - edge0), 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def apply_studio_micro_clarity(img_bgr: np.ndarray) -> np.ndarray:
    """
    Post-AI LAB Luminance Edge-Aware Studio Micro-Clarity pass.
    Boosts fine (1.1px) and medium (2.6px) luminance structure strictly on real edges
    so eyes, hair strands, suit lapels, and fabric folds pop cleanly while flat skies
    and smooth background bokeh remain noise-free with zero color fringing.
    """
    lab = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2LAB).astype(np.float32)
    L = lab[:, :, 0]

    # Scharr gradient edge mask on L* (keeps flat skies & smooth bokeh completely untouched)
    gx = cv2.Sobel(L, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(L, cv2.CV_32F, 0, 1, ksize=3)
    grad = cv2.magnitude(gx, gy)
    edge_mask = _smoothstep(4.5, 22.0, grad)

    # Multi-scale luminance detail extraction (fine micro-texture + medium fabric/hair structure)
    blur_fine = cv2.GaussianBlur(L, (0, 0), sigmaX=1.1)
    blur_med = cv2.GaussianBlur(L, (0, 0), sigmaX=2.6)

    d_fine = np.clip(L - blur_fine, -16.0, 16.0)
    d_med = np.clip(L - blur_med, -14.0, 14.0)

    # Protect bright highlights (white shirts, specular catchlights, bright skies) from halos
    hi_damp = 1.0 - _smoothstep(192.0, 240.0, L)
    fine_boost = (np.maximum(d_fine, 0.0) * hi_damp + np.minimum(d_fine, 0.0)) * (0.48 * edge_mask)
    med_boost = (np.maximum(d_med, 0.0) * hi_damp + np.minimum(d_med, 0.0)) * (0.26 * edge_mask)

    L_sharp = np.clip(L + fine_boost + med_boost, 0.0, 255.0)

    # Gentle edge-gated studio micro-contrast (1.04) with highlight safety
    contrast_gain = 1.0 + 0.04 * (0.20 + 0.80 * edge_mask) * hi_damp
    L_final = np.clip((L_sharp - 128.0) * contrast_gain + 128.0, 0.0, 255.0)

    lab[:, :, 0] = L_final
    return cv2.cvtColor(lab.astype(np.uint8), cv2.COLOR_LAB2BGR)


def apply_natural_skin_brightening(
    img_bgr: np.ndarray,
    face_boxes: Optional[list] = None,
) -> Tuple[np.ndarray, bool]:
    """
    Detect skin & face regions and lift luminance cleanly in CIE LAB space with gentle warm
    radiance and highlight protection so dark/dull skin becomes bright, clear, and glowing
    without washing out white shirts or bright backgrounds.
    """
    h, w = img_bgr.shape[:2]
    lab = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2LAB).astype(np.float32)
    ycrcb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2YCrCb)

    L = lab[:, :, 0]  # 0..255 (OpenCV 8-bit LAB scale)
    A = lab[:, :, 1]
    B = lab[:, :, 2]

    y_ch = ycrcb[:, :, 0].astype(np.float32)
    cr = ycrcb[:, :, 1].astype(np.float32)
    cb = ycrcb[:, :, 2].astype(np.float32)

    # Soft probabilistic skin mask (covers light, medium, South Asian, and deep skin tones)
    cr_w = _smoothstep(129.0, 137.0, cr) * (1.0 - _smoothstep(172.0, 182.0, cr))
    cb_w = _smoothstep(74.0, 82.0, cb) * (1.0 - _smoothstep(123.0, 131.0, cb))
    y_w = _smoothstep(28.0, 52.0, y_ch) * (1.0 - _smoothstep(225.0, 245.0, y_ch))
    skin_mask = cr_w * cb_w * y_w

    # Reinforce face ellipse(s) softly when RetinaFace bounding boxes are available
    if face_boxes:
        face_prior = np.zeros((h, w), dtype=np.float32)
        for box in face_boxes:
            if len(box) < 4:
                continue
            x1, y1, x2, y2 = [float(v) for v in box[:4]]
            cx = int(round((x1 + x2) * 0.5))
            cy = int(round((y1 + y2) * 0.5))
            rx = max(8, int(round((x2 - x1) * 0.52)))
            ry = max(8, int(round((y2 - y1) * 0.58)))
            cv2.ellipse(face_prior, (cx, cy), (rx, ry), 0, 0, 360, 1.0, -1)
        skin_mask = np.clip(skin_mask * (1.0 + 0.35 * face_prior), 0.0, 1.0)

    # Feather generously so mask edges are completely invisible
    k = max(15, (min(h, w) // 40) | 1)
    skin_mask = cv2.GaussianBlur(skin_mask, (k, k), 0)

    # Measure skin & frame luminance to adapt lift automatically
    skin_pixels = L[skin_mask > 0.30]
    frame_mean_l = float(np.mean(L))
    skin_mean_l = float(np.median(skin_pixels)) if skin_pixels.size > 100 else frame_mean_l

    # Adaptive skin lift: stronger on dark/dull skin (< 165), gentle radiance on well-lit skin
    darkness = float(np.clip((178.0 - skin_mean_l) / 92.0, 0.22, 1.0))
    frame_darkness = float(np.clip((138.0 - frame_mean_l) / 72.0, 0.0, 1.0))

    L_norm = L / 255.0
    # Strict highlight protection above L=0.75 keeps white collars/shirts & bright skies intact
    hi_protect = 1.0 - _smoothstep(0.73, 0.94, L_norm)
    shadow_curve = np.power(np.clip(L_norm, 0.02, 1.0), 0.62) * hi_protect

    # 1. Global low-light lift (only triggers when overall photo is underexposed)
    if frame_darkness > 0.05:
        global_lift = frame_darkness * 22.0 * shadow_curve
        L = L + global_lift

    # 2. Targeted natural skin luminance lift + subtle warm skin radiance
    skin_lift = darkness * 24.0 * shadow_curve * skin_mask
    L = np.clip(L + skin_lift, 0.0, 255.0)

    # Gentle warm glow in a*/b* strictly inside non-highlight skin areas
    warm_mask = skin_mask * hi_protect * (0.45 + 0.55 * darkness)
    A = np.clip(A + 1.6 * warm_mask, 0.0, 255.0)
    B = np.clip(B + 2.4 * warm_mask, 0.0, 255.0)

    # Subtle micro-clarity on luminance via gentle CLAHE blend (keeps pores crisp, never harsh)
    L_u8 = np.clip(L, 0, 255).astype(np.uint8)
    clahe = cv2.createCLAHE(clipLimit=1.45, tileGridSize=(8, 8))
    L_clahe = clahe.apply(L_u8).astype(np.float32)
    L_final = np.clip(L * 0.86 + L_clahe * 0.14, 0.0, 255.0)

    out_lab = np.stack([L_final, A, B], axis=2).astype(np.uint8)
    out_bgr = cv2.cvtColor(out_lab, cv2.COLOR_LAB2BGR)
    return out_bgr, True


# ---------------------------------------------------------------------------
# Color & Light Fix (Server-Side High-Precision Pipeline)
# ---------------------------------------------------------------------------
COLOR_PRESETS = {
    "studio": {"denoise": 5, "sharpen": 0.42, "contrast": 1.05, "sat": 1.12, "shadow": 14.0},
    "vivid": {"denoise": 4, "sharpen": 0.48, "contrast": 1.09, "sat": 1.22, "shadow": 12.0},
    "denoise": {"denoise": 9, "sharpen": 0.28, "contrast": 1.04, "sat": 1.08, "shadow": 20.0},
    "crisp": {"denoise": 3, "sharpen": 0.62, "contrast": 1.07, "sat": 1.10, "shadow": 8.0},
}


def run_color_fix(img_bgr: np.ndarray, preset_key: str = "studio") -> np.ndarray:
    cfg = COLOR_PRESETS.get(preset_key, COLOR_PRESETS["studio"])

    # 1. Edge-preserving bilateral denoise
    denoised = cv2.bilateralFilter(img_bgr, d=5, sigmaColor=cfg["denoise"] * 6, sigmaSpace=cfg["denoise"] * 2)

    # 2. Gentle luminance-preserving gray-world white balance
    f = denoised.astype(np.float32)
    means = f.mean(axis=(0, 1)) + 1e-5
    gray = float(means.mean())
    gains = np.clip(gray / means, 0.92, 1.08)
    wb_gains = 1.0 + (gains - 1.0) * 0.40
    wb_norm = max(0.85, 0.114 * wb_gains[0] + 0.587 * wb_gains[1] + 0.299 * wb_gains[2])
    f = np.clip(f * (wb_gains / wb_norm), 0.0, 255.0).astype(np.uint8)

    # 3. LAB shadow lift + subtle contrast + highlight protection
    lab = cv2.cvtColor(f, cv2.COLOR_BGR2LAB).astype(np.float32)
    L = lab[:, :, 0]
    L_norm = L / 255.0
    shadow_mask = np.power(np.clip(1.0 - L_norm * 1.55, 0.0, 1.0), 2.2)
    L = L + cfg["shadow"] * shadow_mask
    L = (L - 128.0) * cfg["contrast"] + 128.0
    lab[:, :, 0] = np.clip(L, 0.0, 255.0)
    out = cv2.cvtColor(lab.astype(np.uint8), cv2.COLOR_LAB2BGR)

    # 4. Natural vibrance boost in HSV
    hsv = cv2.cvtColor(out, cv2.COLOR_BGR2HSV).astype(np.float32)
    s_norm = hsv[:, :, 1] / 255.0
    hsv[:, :, 1] = np.clip(hsv[:, :, 1] * (1.0 + (cfg["sat"] - 1.0) * (1.0 - s_norm * 0.6)), 0.0, 255.0)
    out = cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2BGR)

    # 5. Highlight-protected unsharp mask
    blur = cv2.GaussianBlur(out, (0, 0), sigmaX=1.3)
    detail = out.astype(np.float32) - blur.astype(np.float32)
    detail = np.clip(detail, -26.0, 26.0)
    luma = cv2.cvtColor(out, cv2.COLOR_BGR2GRAY).astype(np.float32) / 255.0
    hi_damp = (1.0 - _smoothstep(0.74, 0.95, luma))[:, :, None]
    pos = np.maximum(detail, 0.0) * hi_damp
    neg = np.minimum(detail, 0.0)
    sharpened = np.clip(out.astype(np.float32) + (pos + neg) * cfg["sharpen"], 0.0, 255.0)
    return sharpened.astype(np.uint8)


def _cap_input_image(img_bgr: np.ndarray, max_side: int) -> np.ndarray:
    h, w = img_bgr.shape[:2]
    longest = max(h, w)
    if longest <= max_side:
        return img_bgr
    ratio = max_side / float(longest)
    new_w = max(16, int(round(w * ratio)))
    new_h = max(16, int(round(h * ratio)))
    return cv2.resize(img_bgr, (new_w, new_h), interpolation=cv2.INTER_AREA)


def _decode_upload_to_bgr(raw_bytes: bytes) -> np.ndarray:
    try:
        pil_img = Image.open(io.BytesIO(raw_bytes))
        pil_img = ImageOps.exif_transpose(pil_img)
        if pil_img.mode != "RGB":
            pil_img = pil_img.convert("RGB")
        rgb = np.array(pil_img)
        return cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Invalid or unsupported image file: {exc}") from exc


def _run_enhancement_sync(
    raw_bytes: bytes,
    mode: str,
    scale: int,
    preset: str,
    enhance_faces: bool,
    skin_brighten: bool,
    strength: float,
    output_format: str,
) -> Tuple[bytes, str, dict]:
    t0 = time.perf_counter()
    orig_bgr = _decode_upload_to_bgr(raw_bytes)
    faces_count = 0
    face_boxes: list = []
    was_brightened = False
    engine_label = "Clarix Server AI"

    try:
        if mode == "color_fix":
            work_bgr = _cap_input_image(orig_bgr, 2400)
            enhanced = run_color_fix(work_bgr, preset)
            engine_label = f"Color Fix ({preset})"

        elif mode == "ultra_4x":
            out_scale = 2 if scale == 2 else 4
            max_in = 896 if (DEVICE.type == "cpu" and out_scale == 2) else (640 if DEVICE.type == "cpu" else 1024)
            work_bgr = _cap_input_image(orig_bgr, max_in)
            upsampler = MODELS.get_realesrgan(variant="x4plus")
            with torch.inference_mode():
                enhanced, _ = upsampler.enhance(work_bgr, outscale=out_scale)
            del work_bgr
            gc.collect()
            enhanced = apply_studio_micro_clarity(enhanced)
            engine_label = f"RealESRGAN_x4plus {out_scale}x"

        else:
            # Default: smart_hd — RealESRGAN_x4plus (tile=256) + GFPGAN v1.4 (weight=0.88)
            max_in = 960 if DEVICE.type == "cpu" else 1200
            work_bgr = _cap_input_image(orig_bgr, max_in)
            upsampler = MODELS.get_realesrgan(variant=ESRGAN_VARIANT)

            if enhance_faces:
                restorer = MODELS.get_gfpgan(upscale=2, bg_upsampler=upsampler)
                with torch.inference_mode():
                    cropped_faces, restored_faces, enhanced = restorer.enhance(
                        work_bgr,
                        has_aligned=False,
                        only_center_face=False,
                        paste_back=True,
                        weight=0.88,
                    )
                faces_count = len(restored_faces) if restored_faces else 0
                if hasattr(restorer, "face_helper") and getattr(restorer.face_helper, "det_faces", None):
                    scale_x = enhanced.shape[1] / max(1, work_bgr.shape[1])
                    scale_y = enhanced.shape[0] / max(1, work_bgr.shape[0])
                    for det in restorer.face_helper.det_faces:
                        if len(det) >= 4:
                            face_boxes.append(
                                [float(det[0]) * scale_x, float(det[1]) * scale_y, float(det[2]) * scale_x, float(det[3]) * scale_y]
                            )
                del cropped_faces, restored_faces
                engine_label = "RealESRGAN_x4plus + GFPGAN v1.4" if faces_count > 0 else "RealESRGAN_x4plus 2x HD"
            else:
                with torch.inference_mode():
                    enhanced, _ = upsampler.enhance(work_bgr, outscale=2)
                engine_label = "RealESRGAN_x4plus 2x HD"

            del work_bgr
            gc.collect()

            # Post-AI Studio Micro-Clarity (LAB luminance edge-aware pop, zero sky noise)
            enhanced = apply_studio_micro_clarity(enhanced)
            gc.collect()

        # Optional LAB Skin & Low-Light Natural Brightening
        if skin_brighten:
            enhanced, was_brightened = apply_natural_skin_brightening(enhanced, face_boxes=face_boxes)
            gc.collect()

        # Blend with original if strength < 1.0
        clamped_strength = float(np.clip(strength, 0.0, 1.0))
        if clamped_strength < 0.995:
            base_ref = cv2.resize(orig_bgr, (enhanced.shape[1], enhanced.shape[0]), interpolation=cv2.INTER_CUBIC)
            enhanced = cv2.addWeighted(enhanced, clamped_strength, base_ref, 1.0 - clamped_strength, 0.0)
            del base_ref

        # Encode output image
        fmt = output_format.lower().strip()
        if fmt in ("jpg", "jpeg"):
            ok, buf = cv2.imencode(".jpg", enhanced, [int(cv2.IMWRITE_JPEG_QUALITY), 95])
            media_type = "image/jpeg"
        else:
            ok, buf = cv2.imencode(".png", enhanced, [int(cv2.IMWRITE_PNG_COMPRESSION), 3])
            media_type = "image/png"

        if not ok:
            raise RuntimeError("Failed to encode enhanced output image")

        elapsed = time.perf_counter() - t0
        meta = {
            "X-Clarix-Engine": engine_label,
            "X-Clarix-Device": str(DEVICE),
            "X-Clarix-Faces": str(faces_count),
            "X-Clarix-Skin-Brightened": "1" if was_brightened else "0",
            "X-Clarix-Width": str(enhanced.shape[1]),
            "X-Clarix-Height": str(enhanced.shape[0]),
            "X-Clarix-Elapsed": f"{elapsed:.2f}",
        }
        return buf.tobytes(), media_type, meta
    finally:
        gc.collect()


# ---------------------------------------------------------------------------
# FastAPI Application
# ---------------------------------------------------------------------------
app = FastAPI(
    title="Clarix AI Photo Enhancer Backend",
    version="1.0.0",
    description="Full-precision Real-ESRGAN + GFPGAN v1.4 + LAB Skin Brightening API",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["GET", "POST", "OPTIONS"],
    allow_headers=["*"],
    expose_headers=[
        "X-Clarix-Engine",
        "X-Clarix-Device",
        "X-Clarix-Faces",
        "X-Clarix-Skin-Brightened",
        "X-Clarix-Width",
        "X-Clarix-Height",
        "X-Clarix-Elapsed",
    ],
)


@app.get("/api/health")
async def health():
    return {
        "status": "ok",
        "service": "clarix-ai-backend",
        "version": "1.0.0",
        "device": str(DEVICE),
        "cpu_threads": _CPU_THREADS,
        "esrgan_variant": ESRGAN_VARIANT,
        "models_loaded": MODELS.loaded_names(),
        "weights_present": sorted([p.name for p in WEIGHTS_DIR.glob("*.pth")]),
    }


@app.post("/api/enhance")
async def enhance_photo(
    file: UploadFile = File(...),
    mode: str = Form("smart_hd"),
    scale: int = Form(4),
    preset: str = Form("studio"),
    enhance_faces: bool = Form(True),
    skin_brighten: bool = Form(True),
    strength: float = Form(1.0),
    output_format: str = Form("png"),
):
    normalized_mode = mode.strip().lower()
    if normalized_mode not in ("smart_hd", "ultra_4x", "color_fix"):
        raise HTTPException(status_code=400, detail=f"Unsupported mode: {mode}")

    raw_bytes = await file.read()
    if not raw_bytes:
        raise HTTPException(status_code=400, detail="Empty file upload")
    if len(raw_bytes) > MAX_UPLOAD_BYTES:
        raise HTTPException(
            status_code=413,
            detail=f"File exceeds maximum allowed size ({MAX_UPLOAD_BYTES // (1024 * 1024)} MB)",
        )

    async with _get_inference_sem():
        try:
            out_bytes, media_type, headers = await asyncio.to_thread(
                _run_enhancement_sync,
                raw_bytes,
                normalized_mode,
                scale,
                preset,
                enhance_faces,
                skin_brighten,
                strength,
                output_format,
            )
        except HTTPException:
            raise
        except Exception as exc:
            logger.exception("Enhancement failed: %s", exc)
            raise HTTPException(status_code=500, detail=f"Enhancement failed: {exc}") from exc

    return Response(content=out_bytes, media_type=media_type, headers=headers)


if __name__ == "__main__":
    import uvicorn

    host = os.getenv("CLARIX_HOST", "0.0.0.0")
    port = int(os.getenv("CLARIX_PORT", "8000"))
    uvicorn.run("server:app", host=host, port=port, workers=1)
