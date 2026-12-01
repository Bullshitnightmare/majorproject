"""Unified chest X-ray image and DICOM loader with patient ID extraction."""

import re
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import numpy as np
from PIL import Image, ImageOps
import pydicom
from pydicom.pixel_data_handlers.util import apply_voi_lut

DICOM_EXTENSIONS = {".dcm", ".dicom"}
IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg"}
SUPPORTED_EXTENSIONS = DICOM_EXTENSIONS | IMAGE_EXTENSIONS


def _to_uint8(arr: np.ndarray) -> np.ndarray:
    """Scale numeric pixel array safely to uint8 [0, 255]."""
    arr = arr.astype(np.float32)
    min_val = float(np.min(arr))
    max_val = float(np.max(arr))
    if max_val - min_val < 1e-6:
        return np.zeros(arr.shape, dtype=np.uint8)
    scaled = (arr - min_val) / (max_val - min_val) * 255.0
    return np.clip(scaled, 0, 255).astype(np.uint8)


def load_dicom_image(path: Path) -> Tuple[np.ndarray, Dict[str, Any]]:
    """Load a DICOM chest X-ray, applying VOI LUT, rescale, and MONOCHROME1 inversion."""
    ds = pydicom.dcmread(str(path))
    pixel_array = ds.pixel_array.astype(np.float32)

    slope = float(getattr(ds, "RescaleSlope", 1.0))
    intercept = float(getattr(ds, "RescaleIntercept", 0.0))
    pixel_array = pixel_array * slope + intercept

    try:
        pixel_array = apply_voi_lut(pixel_array, ds).astype(np.float32)
    except Exception:
        pass

    photometric = str(getattr(ds, "PhotometricInterpretation", "")).upper()
    img_u8 = _to_uint8(pixel_array)
    if photometric == "MONOCHROME1":
        img_u8 = 255 - img_u8

    if img_u8.ndim == 2:
        rgb = np.stack([img_u8, img_u8, img_u8], axis=-1)
    elif img_u8.ndim == 3 and img_u8.shape[-1] >= 3:
        rgb = img_u8[..., :3]
    else:
        rgb = np.repeat(img_u8[..., :1], 3, axis=-1)

    meta = {
        "format": "DICOM",
        "patient_id": str(getattr(ds, "PatientID", "")).strip() or None,
        "modality": str(getattr(ds, "Modality", "")).strip() or None,
        "photometric": photometric or None,
        "orig_height": int(rgb.shape[0]),
        "orig_width": int(rgb.shape[1]),
        "orig_mode": photometric or "MONOCHROME2",
    }
    return rgb, meta


def load_standard_image(path: Path) -> Tuple[np.ndarray, Dict[str, Any]]:
    """Load PNG/JPG/JPEG chest X-ray and convert cleanly to RGB uint8."""
    with Image.open(path) as im:
        im = ImageOps.exif_transpose(im)
        orig_mode = im.mode
        orig_w, orig_h = im.size
        if im.mode in ("RGBA", "LA") or (im.mode == "P" and "transparency" in im.info):
            rgba = im.convert("RGBA")
            bg = Image.new("RGBA", rgba.size, (0, 0, 0, 255))
            rgb_im = Image.alpha_composite(bg, rgba).convert("RGB")
        elif im.mode.startswith("I"):
            arr = np.array(im)
            u8 = _to_uint8(arr)
            rgb_im = Image.fromarray(u8, mode="L").convert("RGB")
        else:
            rgb_im = im.convert("RGB")
        rgb = np.asarray(rgb_im, dtype=np.uint8)

    meta = {
        "format": path.suffix.lower().lstrip(".").upper(),
        "patient_id": None,
        "modality": "XRAY",
        "photometric": None,
        "orig_height": int(orig_h),
        "orig_width": int(orig_w),
        "orig_mode": orig_mode,
    }
    return rgb, meta


def load_medical_image(path: Path) -> Tuple[np.ndarray, Dict[str, Any]]:
    """Load DICOM or PNG/JPG/JPEG image into an RGB uint8 numpy array [H, W, 3]."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Image file does not exist: {path}")
    ext = path.suffix.lower()
    if ext in DICOM_EXTENSIONS:
        return load_dicom_image(path)
    if ext in IMAGE_EXTENSIONS:
        return load_standard_image(path)
    raise ValueError(f"Unsupported image extension '{ext}' for {path}")


def extract_patient_id(path: Path, dicom_patient_id: Optional[str] = None) -> str:
    """Extract patient identifier from DICOM metadata or standard CXR filename patterns."""
    if dicom_patient_id:
        return f"dcm_{dicom_patient_id}"

    name = path.name
    nih_match = re.match(r"^(\d{8})_\d{3}\.", name)
    if nih_match:
        return f"nih_{nih_match.group(1)}"

    kermany_match = re.match(r"^(person\d+)_", name, flags=re.IGNORECASE)
    if kermany_match:
        return f"kermany_{kermany_match.group(1).lower()}"

    return f"sample_{path.stem}"
