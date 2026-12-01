"""Dataset auditor: integrity checks, duplicate detection, and leak-free patient splits."""

import hashlib
import json
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from PIL import Image
import pydicom

from .io import DICOM_EXTENSIONS, SUPPORTED_EXTENSIONS, extract_patient_id


def _verify_image_integrity(path: Path) -> Tuple[bool, Optional[str], Dict[str, Any]]:
    """Verify image readability without keeping huge arrays in memory."""
    ext = path.suffix.lower()
    try:
        if ext in DICOM_EXTENSIONS:
            ds = pydicom.dcmread(str(path), force=False)
            _ = ds.pixel_array.shape
            pid = str(getattr(ds, "PatientID", "")).strip() or None
            return True, None, {
                "format": "DICOM",
                "mode": str(getattr(ds, "PhotometricInterpretation", "DICOM")),
                "width": int(getattr(ds, "Columns", ds.pixel_array.shape[1])),
                "height": int(getattr(ds, "Rows", ds.pixel_array.shape[0])),
                "dicom_patient_id": pid,
            }
        with Image.open(path) as im:
            im.verify()
        with Image.open(path) as im:
            w, h = im.size
            mode = im.mode
        return True, None, {
            "format": ext.lstrip(".").upper(),
            "mode": mode,
            "width": int(w),
            "height": int(h),
            "dicom_patient_id": None,
        }
    except Exception as exc:
        return False, str(exc), {}


def _assign_patient_grouped_splits(
    df: pd.DataFrame,
    split_ratios: Dict[str, float],
    seed: int = 42,
) -> pd.Series:
    """
    Assign each patient_id to train/val/test preserving class proportions with zero patient leakage.

    Patients appearing in multiple classes are assigned first so multi-class patient counts
    remain balanced across splits.
    """
    rng = np.random.default_rng(seed)
    classes = sorted(df["label"].unique().tolist())
    split_names = ["train", "val", "test"]
    ratios = np.array([split_ratios[s] for s in split_names], dtype=np.float64)
    ratios = ratios / ratios.sum()

    total_class_counts = df["label"].value_counts().to_dict()
    target_counts = {
        s: {c: total_class_counts[c] * ratios[idx] for c in classes}
        for idx, s in enumerate(split_names)
    }
    current_counts = {s: {c: 0 for c in classes} for s in split_names}

    patient_groups = df.groupby("patient_id")["label"].apply(list).to_dict()
    patients = list(patient_groups.keys())
    rng.shuffle(patients)
    # Assign multi-class / large patient groups first for tighter balance
    patients.sort(key=lambda p: (-len(set(patient_groups[p])), -len(patient_groups[p])))

    patient_to_split: Dict[str, str] = {}
    for pid in patients:
        p_labels = Counter(patient_groups[pid])
        best_split = None
        best_delta = float("inf")
        for s in split_names:
            # Change in global chi-squared imbalance across all classes when adding pid to split s
            delta = 0.0
            for c, k in p_labels.items():
                target = max(target_counts[s][c], 1.0)
                curr = current_counts[s][c]
                before = ((curr - target) ** 2) / target
                after = ((curr + k - target) ** 2) / target
                delta += after - before
            if delta < best_delta:
                best_delta = delta
                best_split = s
        patient_to_split[pid] = best_split  # type: ignore[assignment]
        for c, cnt in p_labels.items():
            current_counts[best_split][c] += cnt  # type: ignore[index]

    return df["patient_id"].map(patient_to_split)


def run_dataset_audit(
    data_dir: Path,
    outputs_dir: Path,
    class_folder_map: Optional[Dict[str, str]] = None,
    split_ratios: Optional[Dict[str, float]] = None,
    severity_annotations_csv: Optional[Path] = None,
    quarantine_cross_class_duplicates: bool = True,
    seed: int = 42,
) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """
    Scan data_dir, verify images, detect duplicates/leakage, merge optional severity labels,
    and write manifest.csv + dataset_audit.json.
    """
    data_dir = Path(data_dir)
    outputs_dir = Path(outputs_dir)
    outputs_dir.mkdir(parents=True, exist_ok=True)

    if split_ratios is None:
        split_ratios = {"train": 0.70, "val": 0.15, "test": 0.15}

    if not data_dir.exists():
        raise FileNotFoundError(f"Data directory not found: {data_dir}")

    class_dirs = sorted(p for p in data_dir.iterdir() if p.is_dir())
    records: List[Dict[str, Any]] = []
    corrupted_records: List[Dict[str, Any]] = []
    unsupported_files: List[str] = []

    for cls_dir in class_dirs:
        raw_class = cls_dir.name
        std_class = class_folder_map.get(raw_class, raw_class) if class_folder_map else raw_class
        for file_path in sorted(cls_dir.rglob("*")):
            if not file_path.is_file():
                continue
            if file_path.suffix.lower() not in SUPPORTED_EXTENSIONS:
                unsupported_files.append(str(file_path))
                continue

            ok, err, meta = _verify_image_integrity(file_path)
            if not ok:
                corrupted_records.append({
                    "path": str(file_path),
                    "raw_class": raw_class,
                    "label": std_class,
                    "error": err,
                })
                continue

            md5 = hashlib.md5(file_path.read_bytes()).hexdigest()
            rel_path = file_path.relative_to(data_dir).as_posix()
            pid = extract_patient_id(file_path, meta.get("dicom_patient_id"))
            records.append({
                "relative_path": rel_path,
                "abs_path": str(file_path.resolve()),
                "filename": file_path.name,
                "raw_class": raw_class,
                "label": std_class,
                "patient_id": pid,
                "md5": md5,
                "format": meta["format"],
                "mode": meta["mode"],
                "width": meta["width"],
                "height": meta["height"],
            })

    df = pd.DataFrame(records)
    if df.empty:
        raise RuntimeError(f"No valid images found inside {data_dir}")

    # Detect exact duplicates (within-class and cross-class)
    md5_classes = df.groupby("md5")["label"].nunique()
    cross_class_md5s = set(md5_classes[md5_classes > 1].index)
    md5_counts = df["md5"].value_counts()
    within_class_dup_md5s = set(md5_counts[md5_counts > 1].index) - cross_class_md5s

    df["is_cross_class_duplicate"] = df["md5"].isin(cross_class_md5s)
    df["is_within_class_duplicate"] = df["md5"].isin(within_class_dup_md5s)
    df["excluded_reason"] = ""

    if quarantine_cross_class_duplicates and cross_class_md5s:
        df.loc[df["is_cross_class_duplicate"], "excluded_reason"] = "cross_class_duplicate"

    # Keep only canonical first occurrence for within-class exact duplicates
    seen_within = set()
    for idx, row in df.iterrows():
        if row["excluded_reason"]:
            continue
        if row["is_within_class_duplicate"]:
            if row["md5"] in seen_within:
                df.at[idx, "excluded_reason"] = "within_class_duplicate_extra"
            else:
                seen_within.add(row["md5"])

    # Merge optional real severity annotations (NEVER fabricate)
    df["severity_score"] = np.nan
    df["has_severity"] = False
    severity_source = None
    if severity_annotations_csv is not None and Path(severity_annotations_csv).exists():
        sev_df = pd.read_csv(severity_annotations_csv)
        severity_source = str(severity_annotations_csv)
        if "relative_path" in sev_df.columns and "severity_score" in sev_df.columns:
            sev_map = sev_df.set_index("relative_path")["severity_score"].to_dict()
            df["severity_score"] = df["relative_path"].map(sev_map)
        elif "filename" in sev_df.columns and "severity_score" in sev_df.columns:
            sev_map = sev_df.set_index("filename")["severity_score"].to_dict()
            df["severity_score"] = df["filename"].map(sev_map)
        df["has_severity"] = df["severity_score"].notna()

    # Patient-level cross-class check
    patient_class_sets = df[df["excluded_reason"] == ""].groupby("patient_id")["label"].nunique()
    multi_class_patients = int((patient_class_sets > 1).sum())

    # Assign splits strictly on included rows, grouped by patient_id
    df["split"] = "excluded"
    included_mask = df["excluded_reason"] == ""
    included_df = df.loc[included_mask].copy()
    included_splits = _assign_patient_grouped_splits(included_df, split_ratios, seed=seed)
    df.loc[included_mask, "split"] = included_splits

    # Map labels to sorted integer class IDs
    classes = sorted(df.loc[included_mask, "label"].unique().tolist())
    label_to_idx = {c: i for i, c in enumerate(classes)}
    df["label_idx"] = df["label"].map(label_to_idx)

    # Verify zero patient overlap between train/val/test
    split_patients = {
        s: set(df.loc[df["split"] == s, "patient_id"])
        for s in ["train", "val", "test"]
    }
    leakage_pairs = {
        "train_val": len(split_patients["train"] & split_patients["val"]),
        "train_test": len(split_patients["train"] & split_patients["test"]),
        "val_test": len(split_patients["val"] & split_patients["test"]),
    }

    manifest_path = outputs_dir / "manifest.csv"
    df.to_csv(manifest_path, index=False)

    split_class_table = (
        df[df["split"] != "excluded"]
        .groupby(["split", "label"])
        .size()
        .unstack(fill_value=0)
        .to_dict(orient="index")
    )

    audit_summary: Dict[str, Any] = {
        "data_dir": str(data_dir.resolve()),
        "total_scanned_valid_images": int(len(df)),
        "total_included_images": int(included_mask.sum()),
        "total_excluded_images": int((~included_mask).sum()),
        "corrupted_images_count": len(corrupted_records),
        "corrupted_images": corrupted_records[:50],
        "unsupported_files_count": len(unsupported_files),
        "cross_class_duplicate_groups": int(len(cross_class_md5s)),
        "cross_class_duplicate_images": int(df["is_cross_class_duplicate"].sum()),
        "within_class_duplicate_groups": int(len(within_class_dup_md5s)),
        "classes": classes,
        "label_to_idx": label_to_idx,
        "unique_patients_included": int(df.loc[included_mask, "patient_id"].nunique()),
        "multi_class_patients": multi_class_patients,
        "patient_leakage_overlap": leakage_pairs,
        "formats": df["format"].value_counts().to_dict(),
        "split_class_distribution": split_class_table,
        "severity_annotations_present": int(df["has_severity"].sum()),
        "severity_source": severity_source,
    }

    audit_path = outputs_dir / "dataset_audit.json"
    with audit_path.open("w", encoding="utf-8") as f:
        json.dump(audit_summary, f, indent=2)

    return df, audit_summary
