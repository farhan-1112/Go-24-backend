import io
from typing import Any, Dict, Optional

import numpy as np
from PIL import Image, ImageOps

DEFAULT_PREPROCESSING: Dict[str, Any] = {
    "resize_short_side": 256,
    "crop_size": 224,
    "mean": [0.485, 0.456, 0.406],
    "std": [0.229, 0.224, 0.225],
}


def resize_and_center_crop(pil_img: Image.Image, resize_short_side: int = 256, crop_size: int = 224) -> Image.Image:
    """Deterministic resize preserving aspect ratio + center crop matching torchvision Eval transforms."""
    img = ImageOps.exif_transpose(pil_img).convert("RGB")
    w, h = img.size
    if w <= 0 or h <= 0:
        raise ValueError("Invalid image dimensions")

    if w < h:
        new_w = resize_short_side
        new_h = max(crop_size, int(round(h * (resize_short_side / w))))
    else:
        new_h = resize_short_side
        new_w = max(crop_size, int(round(w * (resize_short_side / h))))

    if (new_w, new_h) != (w, h):
        img = img.resize((new_w, new_h), Image.Resampling.BILINEAR)

    left = max(0, (img.width - crop_size) // 2)
    top = max(0, (img.height - crop_size) // 2)
    return img.crop((left, top, left + crop_size, top + crop_size))


def preprocess_pil_to_tensor(pil_img: Image.Image, spec: Optional[Dict[str, Any]] = None) -> np.ndarray:
    """Converts PIL image into NCHW float32 tensor (1, 3, H, W) using manifest spec."""
    cfg = {**DEFAULT_PREPROCESSING, **(spec or {})}
    cropped = resize_and_center_crop(
        pil_img,
        resize_short_side=int(cfg["resize_short_side"]),
        crop_size=int(cfg["crop_size"]),
    )
    arr = np.asarray(cropped, dtype=np.float32) / 255.0
    mean = np.asarray(cfg["mean"], dtype=np.float32).reshape(1, 1, 3)
    std = np.asarray(cfg["std"], dtype=np.float32).reshape(1, 1, 3)
    normed = (arr - mean) / std
    nchw = np.transpose(normed, (2, 0, 1))[None, ...]
    return np.ascontiguousarray(nchw, dtype=np.float32)


def preprocess_bytes_to_tensor(image_bytes: bytes, spec: Optional[Dict[str, Any]] = None) -> np.ndarray:
    """Decodes raw image bytes safely and produces an NCHW float32 tensor."""
    Image.MAX_IMAGE_PIXELS = 50_000_000
    with Image.open(io.BytesIO(image_bytes)) as img:
        img.load()
        return preprocess_pil_to_tensor(img, spec=spec)


def simulate_backend_jpeg(pil_img: Image.Image, max_side: int = 1600, quality: int = 80) -> Image.Image:
    """Mirrors EvidenceService public JPEG sanitization so training matches backend inputs."""
    img = ImageOps.exif_transpose(pil_img).convert("RGB")
    if max(img.size) > max_side:
        img.thumbnail((max_side, max_side), Image.Resampling.LANCZOS)
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=quality, optimize=True)
    buf.seek(0)
    with Image.open(buf) as sanitized:
        sanitized.load()
        return sanitized.copy()
