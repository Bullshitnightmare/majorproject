"""Chest X-ray preprocessing: resizing, denoising, CLAHE enhancement, normalization, and comparison."""

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import cv2
import matplotlib.pyplot as plt
import numpy as np
from skimage.metrics import peak_signal_noise_ratio, structural_similarity

from src.data.io import load_medical_image


@dataclass
class PreprocessingConfig:
    image_size: int = 224
    denoiser: str = "bilateral"      # none, gaussian, median, bilateral, nlm
    enhancement: str = "clahe"       # none, clahe, hist_eq
    clahe_clip_limit: float = 2.0
    clahe_tile_grid: Tuple[int, int] = (8, 8)
    imagenet_mean: Tuple[float, float, float] = (0.485, 0.456, 0.406)
    imagenet_std: Tuple[float, float, float] = (0.229, 0.224, 0.225)


def resize_medical_image(rgb: np.ndarray, size: int = 224) -> np.ndarray:
    """Resize image using INTER_AREA for downscaling and INTER_CUBIC for upscaling."""
    h, w = rgb.shape[:2]
    interp = cv2.INTER_AREA if (h > size or w > size) else cv2.INTER_CUBIC
    return cv2.resize(rgb, (size, size), interpolation=interp)


def apply_denoiser(gray: np.ndarray, method: str = "bilateral") -> np.ndarray:
    """Apply selected denoising filter to a uint8 grayscale image while preserving anatomy."""
    method = method.lower()
    if method == "none":
        return gray.copy()
    if method == "gaussian":
        return cv2.GaussianBlur(gray, (3, 3), sigmaX=0.8)
    if method == "median":
        return cv2.medianBlur(gray, 3)
    if method == "bilateral":
        # Edge-preserving smoothing: suppresses sensor noise without blurring vascular/pleural borders
        return cv2.bilateralFilter(gray, d=5, sigmaColor=25, sigmaSpace=25)
    if method == "nlm":
        return cv2.fastNlMeansDenoising(gray, None, h=6, templateWindowSize=7, searchWindowSize=21)
    raise ValueError(f"Unsupported denoiser: {method}")


def apply_enhancement(
    gray: np.ndarray,
    method: str = "clahe",
    clip_limit: float = 2.0,
    tile_grid: Tuple[int, int] = (8, 8),
) -> np.ndarray:
    """Apply contrast enhancement to uint8 grayscale chest X-ray."""
    method = method.lower()
    if method == "none":
        return gray.copy()
    if method == "clahe":
        clahe = cv2.createCLAHE(clipLimit=float(clip_limit), tileGridSize=tuple(tile_grid))
        return clahe.apply(gray)
    if method == "hist_eq":
        return cv2.equalizeHist(gray)
    raise ValueError(f"Unsupported enhancement: {method}")


class ChestXrayPreprocessor:
    """End-to-end preprocessing pipeline returning both intermediate stages and DenseNet121 input."""

    def __init__(self, config: Optional[PreprocessingConfig] = None) -> None:
        self.cfg = config or PreprocessingConfig()

    def process_stages(self, rgb: np.ndarray) -> Dict[str, np.ndarray]:
        """Return intermediate uint8 images for inspection and visualization."""
        resized_rgb = resize_medical_image(rgb, self.cfg.image_size)
        gray = cv2.cvtColor(resized_rgb, cv2.COLOR_RGB2GRAY)
        denoised = apply_denoiser(gray, self.cfg.denoiser)
        enhanced = apply_enhancement(
            denoised,
            method=self.cfg.enhancement,
            clip_limit=self.cfg.clahe_clip_limit,
            tile_grid=self.cfg.clahe_tile_grid,
        )
        final_rgb = cv2.cvtColor(enhanced, cv2.COLOR_GRAY2RGB)
        return {
            "original_rgb": rgb,
            "resized_rgb": resized_rgb,
            "grayscale": gray,
            "denoised": denoised,
            "enhanced": enhanced,
            "final_rgb": final_rgb,
        }

    def __call__(self, rgb: np.ndarray) -> np.ndarray:
        """Process RGB chest X-ray to [H, W, 3] uint8 ready for tensor normalization."""
        return self.process_stages(rgb)["final_rgb"]

    def to_normalized_float(self, final_rgb: np.ndarray) -> np.ndarray:
        """Normalize uint8 [H, W, 3] image to ImageNet float32 [H, W, 3]."""
        mean = np.array(self.cfg.imagenet_mean, dtype=np.float32).reshape(1, 1, 3)
        std = np.array(self.cfg.imagenet_std, dtype=np.float32).reshape(1, 1, 3)
        scaled = final_rgb.astype(np.float32) / 255.0
        return (scaled - mean) / std


def medical_train_augment(rgb: np.ndarray) -> np.ndarray:
    """
    Mild medically safe spatial & photometric augmentation for chest X-rays.
    Avoids vertical flips or extreme rotations that invert thoracic anatomy.
    """
    h, w = rgb.shape[:2]
    out = rgb.copy()

    # Mild rotation/translation/scale (+/- 6 deg, +/- 4% shift)
    angle = float(np.random.uniform(-6.0, 6.0))
    scale = float(np.random.uniform(0.96, 1.04))
    tx = float(np.random.uniform(-0.04, 0.04) * w)
    ty = float(np.random.uniform(-0.04, 0.04) * h)
    mat = cv2.getRotationMatrix2D((w / 2.0, h / 2.0), angle, scale)
    mat[0, 2] += tx
    mat[1, 2] += ty
    out = cv2.warpAffine(out, mat, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT_101)

    # Mild brightness/contrast jitter (+/- 8%)
    alpha = float(np.random.uniform(0.92, 1.08))
    beta = float(np.random.uniform(-8.0, 8.0))
    out = np.clip(out.astype(np.float32) * alpha + beta, 0, 255).astype(np.uint8)
    return out


def compare_denoisers(rgb: np.ndarray, image_size: int = 224) -> List[Dict[str, Any]]:
    """
    Evaluate candidate noise removal techniques against resized grayscale reference
    using PSNR, SSIM, estimated SNR, and Laplacian edge sharpness retention.
    """
    resized = resize_medical_image(rgb, image_size)
    gray = cv2.cvtColor(resized, cv2.COLOR_RGB2GRAY)
    orig_lap_var = float(cv2.Laplacian(gray, cv2.CV_64F).var()) + 1e-8

    results: List[Dict[str, Any]] = []
    for method in ("none", "gaussian", "median", "bilateral", "nlm"):
        den = apply_denoiser(gray, method)
        psnr = float("inf") if method == "none" else float(peak_signal_noise_ratio(gray, den, data_range=255))
        ssim = float(structural_similarity(gray, den, data_range=255))
        lap_var = float(cv2.Laplacian(den, cv2.CV_64F).var())
        edge_retention = lap_var / orig_lap_var
        noise_residual = gray.astype(np.float32) - den.astype(np.float32)
        noise_std = float(np.std(noise_residual)) + 1e-8
        snr = float(20.0 * np.log10((np.mean(den) + 1e-8) / noise_std)) if method != "none" else float("inf")

        results.append({
            "method": method,
            "psnr_db": round(psnr, 3) if np.isfinite(psnr) else "inf",
            "ssim": round(ssim, 4),
            "edge_retention_ratio": round(edge_retention, 4),
            "snr_db": round(snr, 3) if np.isfinite(snr) else "inf",
        })
    return results


def save_preprocessing_comparison(
    image_paths: List[Path],
    labels: List[str],
    output_path: Path,
    config: Optional[PreprocessingConfig] = None,
) -> Path:
    """
    Generate side-by-side comparison figure of Original, Denoised, CLAHE Enhanced,
    and Intensity Histograms across sample images.
    """
    preprocessor = ChestXrayPreprocessor(config)
    n = len(image_paths)
    fig, axes = plt.subplots(n, 4, figsize=(16, 4 * n))
    if n == 1:
        axes = np.expand_dims(axes, axis=0)

    for row_idx, (img_path, lbl) in enumerate(zip(image_paths, labels)):
        rgb, _ = load_medical_image(Path(img_path))
        stages = preprocessor.process_stages(rgb)

        axes[row_idx, 0].imshow(stages["resized_rgb"])
        axes[row_idx, 0].set_title(f"{lbl}\nOriginal (Resized {preprocessor.cfg.image_size}x{preprocessor.cfg.image_size})")
        axes[row_idx, 0].axis("off")

        axes[row_idx, 1].imshow(stages["denoised"], cmap="gray")
        axes[row_idx, 1].set_title(f"Denoised ({preprocessor.cfg.denoiser})")
        axes[row_idx, 1].axis("off")

        axes[row_idx, 2].imshow(stages["enhanced"], cmap="gray")
        axes[row_idx, 2].set_title(f"Enhanced ({preprocessor.cfg.enhancement.upper()})")
        axes[row_idx, 2].axis("off")

        axes[row_idx, 3].hist(stages["grayscale"].ravel(), bins=64, alpha=0.5, label="Original", color="steelblue")
        axes[row_idx, 3].hist(stages["enhanced"].ravel(), bins=64, alpha=0.5, label="Preprocessed", color="darkorange")
        axes[row_idx, 3].set_title("Intensity Histogram")
        axes[row_idx, 3].legend(loc="upper right", fontsize=8)

    plt.tight_layout()
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return output_path
