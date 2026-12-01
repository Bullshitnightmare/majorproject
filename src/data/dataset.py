"""PyTorch Dataset and DataLoader builders for multi-task chest X-ray training."""

import hashlib
import json
from pathlib import Path
from typing import Any, Callable, Dict, Optional, Tuple

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm

from .io import load_medical_image


def _resolve_image_path(row: pd.Series, data_dir: Optional[Path]) -> Path:
    img_path = Path(str(row["abs_path"]))
    if not img_path.exists() and data_dir is not None and "relative_path" in row:
        candidate = data_dir / str(row["relative_path"])
        if candidate.exists():
            img_path = candidate
    return img_path


def build_preprocessed_cache(
    manifest_df: pd.DataFrame,
    preprocess_fn: Any,
    cache_dir: Path,
    data_dir: Optional[Path] = Path("data"),
) -> Tuple[Path, Dict[str, int]]:
    """
    Precompute deterministic preprocessed [H, W] uint8 images once into a read-only
    memory-mapped .npy file so multi-epoch HPA/training/ablation runs avoid repeated
    1024x1024 disk decoding and bilateral/CLAHE CPU bottlenecks.
    """
    cache_dir = Path(cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)

    prep_cfg = getattr(preprocess_fn, "cfg", None)
    cfg_sig = {
        "image_size": int(getattr(prep_cfg, "image_size", 224)),
        "denoiser": str(getattr(prep_cfg, "denoiser", "bilateral")),
        "enhancement": str(getattr(prep_cfg, "enhancement", "clahe")),
        "clahe_clip_limit": float(getattr(prep_cfg, "clahe_clip_limit", 2.0)),
        "clahe_tile_grid": list(getattr(prep_cfg, "clahe_tile_grid", (8, 8))),
    }
    included_df = manifest_df[manifest_df["split"] != "excluded"].reset_index(drop=True)
    rel_keys = included_df["relative_path"].astype(str).tolist()
    md5s = included_df["md5"].astype(str).tolist() if "md5" in included_df.columns else rel_keys

    hasher = hashlib.md5(json.dumps(cfg_sig, sort_keys=True).encode("utf-8"))
    for k, m in zip(rel_keys, md5s):
        hasher.update(f"{k}:{m}|".encode("utf-8"))
    cache_key = hasher.hexdigest()[:12]

    npy_path = cache_dir / f"prep_{cache_key}.npy"
    idx_path = cache_dir / f"prep_{cache_key}_index.json"

    if npy_path.exists() and idx_path.exists():
        index_map = json.loads(idx_path.read_text(encoding="utf-8"))
        if len(index_map) == len(rel_keys):
            return npy_path, index_map

    size = cfg_sig["image_size"]
    n_items = len(included_df)
    tmp_npy = cache_dir / f"prep_{cache_key}.tmp.npy"
    arr = np.lib.format.open_memmap(
        tmp_npy, mode="w+", dtype=np.uint8, shape=(n_items, size, size)
    )

    index_map: Dict[str, int] = {}
    for idx in tqdm(range(n_items), desc="Caching 224x224 preprocessed images", leave=False):
        row = included_df.iloc[idx]
        rel = str(row["relative_path"])
        img_path = _resolve_image_path(row, data_dir)
        rgb, _ = load_medical_image(img_path)
        processed_rgb = preprocess_fn(rgb)  # [H, W, 3] grayscale-replicated uint8
        arr[idx] = processed_rgb[:, :, 0]
        index_map[rel] = idx

    arr.flush()
    del arr
    tmp_npy.replace(npy_path)
    idx_path.write_text(json.dumps(index_map), encoding="utf-8")
    return npy_path, index_map


class ChestXrayMultiTaskDataset(Dataset):
    """
    Loads chest X-rays from manifest.csv and returns:
      - image tensor [3, H, W]
      - class label (int64)
      - severity score (float32, 0.0 placeholder when missing)
      - severity mask (bool, True only when ground-truth severity exists)
      - metadata dict (path, patient_id)
    """

    def __init__(
        self,
        df: pd.DataFrame,
        preprocess_fn: Callable[[np.ndarray], np.ndarray],
        augment_fn: Optional[Callable[[np.ndarray], np.ndarray]] = None,
        mean: Tuple[float, float, float] = (0.485, 0.456, 0.406),
        std: Tuple[float, float, float] = (0.229, 0.224, 0.225),
        data_dir: Optional[Path] = Path("data"),
        cache_npy_path: Optional[Path] = None,
        cache_index: Optional[Dict[str, int]] = None,
    ) -> None:
        self.df = df.reset_index(drop=True)
        self.preprocess_fn = preprocess_fn
        self.augment_fn = augment_fn
        self.mean = np.array(mean, dtype=np.float32).reshape(1, 1, 3)
        self.std = np.array(std, dtype=np.float32).reshape(1, 1, 3)
        self.data_dir = Path(data_dir) if data_dir is not None else None
        self.cache_npy_path = str(cache_npy_path) if cache_npy_path is not None else None
        self.cache_index = cache_index
        self._mmap: Optional[np.ndarray] = None

    def __len__(self) -> int:
        return len(self.df)

    def _get_mmap(self) -> Optional[np.ndarray]:
        if self._mmap is None and self.cache_npy_path is not None:
            self._mmap = np.load(self.cache_npy_path, mmap_mode="r")
        return self._mmap

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        row = self.df.iloc[idx]
        img_path = _resolve_image_path(row, self.data_dir)
        rel = str(row.get("relative_path", ""))

        processed: Optional[np.ndarray] = None
        if self.cache_npy_path is not None and self.cache_index is not None and rel in self.cache_index:
            mmap_arr = self._get_mmap()
            if mmap_arr is not None:
                gray = np.asarray(mmap_arr[self.cache_index[rel]])
                processed = np.repeat(gray[..., None], 3, axis=-1)

        if processed is None:
            rgb, _ = load_medical_image(img_path)
            processed = self.preprocess_fn(rgb)  # uint8 [H, W, 3]

        if self.augment_fn is not None:
            processed = self.augment_fn(processed)

        # Normalize to [0, 1] then ImageNet mean/std
        norm = processed.astype(np.float32) / 255.0
        norm = (norm - self.mean) / self.std
        tensor = torch.from_numpy(np.transpose(norm, (2, 0, 1)).copy()).float()

        has_sev = bool(row.get("has_severity", False))
        sev_val = float(row["severity_score"]) if has_sev and pd.notna(row["severity_score"]) else 0.0

        return {
            "image": tensor,
            "label": torch.tensor(int(row["label_idx"]), dtype=torch.long),
            "severity": torch.tensor(sev_val, dtype=torch.float32),
            "severity_mask": torch.tensor(has_sev, dtype=torch.bool),
            "path": str(img_path),
            "patient_id": str(row["patient_id"]),
        }


def compute_class_weights(train_df: pd.DataFrame, num_classes: int) -> torch.Tensor:
    """Compute inverse-frequency balanced class weights from training split only."""
    counts = train_df["label_idx"].value_counts().to_dict()
    total = len(train_df)
    weights = []
    for c in range(num_classes):
        cnt = max(counts.get(c, 1), 1)
        weights.append(total / (num_classes * cnt))
    return torch.tensor(weights, dtype=torch.float32)


def build_dataloaders(
    manifest_df: pd.DataFrame,
    preprocess_fn: Callable[[np.ndarray], np.ndarray],
    train_augment_fn: Optional[Callable[[np.ndarray], np.ndarray]] = None,
    batch_size: int = 32,
    num_workers: int = 2,
    mean: Tuple[float, float, float] = (0.485, 0.456, 0.406),
    std: Tuple[float, float, float] = (0.229, 0.224, 0.225),
    pin_memory: bool = True,
    data_dir: Optional[Path] = Path("data"),
    cache_npy_path: Optional[Path] = None,
    cache_index: Optional[Dict[str, int]] = None,
) -> Dict[str, DataLoader]:
    """Create train, val, and test DataLoaders from manifest DataFrame."""
    loaders: Dict[str, DataLoader] = {}
    loader_kwargs: Dict[str, Any] = {}
    if num_workers > 0:
        loader_kwargs["persistent_workers"] = True
        loader_kwargs["prefetch_factor"] = 2

    for split in ("train", "val", "test"):
        sub_df = manifest_df[manifest_df["split"] == split].reset_index(drop=True)
        aug = train_augment_fn if split == "train" else None
        ds = ChestXrayMultiTaskDataset(
            df=sub_df,
            preprocess_fn=preprocess_fn,
            augment_fn=aug,
            mean=mean,
            std=std,
            data_dir=data_dir,
            cache_npy_path=cache_npy_path,
            cache_index=cache_index,
        )
        loaders[split] = DataLoader(
            ds,
            batch_size=batch_size,
            shuffle=(split == "train"),
            num_workers=num_workers,
            pin_memory=pin_memory,
            drop_last=False,
            **loader_kwargs,
        )
    return loaders
