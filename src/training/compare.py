"""Ablation & model comparison across attention variants using identical patient-grouped splits."""

import json
import os
import shutil
from pathlib import Path
from typing import Any, Dict, List, Optional

import matplotlib.pyplot as plt
import pandas as pd

from src.data.dataset import build_preprocessed_cache
from src.preprocessing.pipeline import ChestXrayPreprocessor, PreprocessingConfig
from .evaluate import run_test_evaluation
from .trainer import run_training


DEFAULT_VARIANTS = [
    {"name": "DenseNet121 (Baseline)", "attention_type": "none"},
    {"name": "DenseNet121 + Channel Attention", "attention_type": "channel"},
    {"name": "DenseNet121 + Spatial Attention", "attention_type": "spatial"},
    {"name": "DenseNet121 + Dual Attention (Proposed)", "attention_type": "dual"},
]


def _sync_variant_to_drive(v_dir: Path, v_slug: str) -> None:
    drive_out = os.environ.get("COLAB_DRIVE_OUTPUTS_DIR")
    if not drive_out:
        return
    target = Path(drive_out) / "comparison" / v_slug
    if target.exists():
        shutil.rmtree(target)
    shutil.copytree(v_dir, target)


def run_model_comparison(
    cfg: Dict[str, Any],
    manifest_df: pd.DataFrame,
    out_dir: Optional[Path] = None,
    override_hparams: Optional[Dict[str, Any]] = None,
) -> pd.DataFrame:
    """Train and evaluate all attention ablation variants on the exact same splits (resumable)."""
    comp_dir = Path(out_dir) if out_dir is not None else Path(cfg["data"]["outputs_dir"]) / "comparison"
    comp_dir.mkdir(parents=True, exist_ok=True)

    cache_npy_path, cache_index = None, None
    if len(manifest_df) >= 20:
        prep_cfg = PreprocessingConfig(
            image_size=int(cfg["preprocessing"]["image_size"]),
            denoiser=cfg["preprocessing"]["denoiser"],
            enhancement=cfg["preprocessing"]["enhancement"],
            clahe_clip_limit=float(cfg["preprocessing"]["clahe_clip_limit"]),
            clahe_tile_grid=tuple(cfg["preprocessing"]["clahe_tile_grid"]),
            imagenet_mean=tuple(cfg["preprocessing"]["imagenet_mean"]),
            imagenet_std=tuple(cfg["preprocessing"]["imagenet_std"]),
        )
        cache_dir = Path(cfg["data"]["outputs_dir"]) / ".preprocessed_cache"
        cache_npy_path, cache_index = build_preprocessed_cache(
            manifest_df=manifest_df,
            preprocess_fn=ChestXrayPreprocessor(prep_cfg),
            cache_dir=cache_dir,
            data_dir=Path(cfg["data"]["data_dir"]),
        )

    rows: List[Dict[str, Any]] = []
    for variant in DEFAULT_VARIANTS:
        v_slug = variant["attention_type"]
        v_dir = comp_dir / v_slug
        summary_file = v_dir / "training" / "training_summary.json"
        eval_file = v_dir / "evaluation" / "evaluation_report.json"

        if summary_file.exists() and eval_file.exists():
            print(f"[Compare] Reusing completed variant '{variant['name']}' from {v_dir}")
            train_summary = json.loads(summary_file.read_text(encoding="utf-8"))
            eval_res = json.loads(eval_file.read_text(encoding="utf-8"))
            best_epoch = train_summary["best_epoch"]
            val_acc = train_summary["best_val_metrics"].get("accuracy")
            m = eval_res["metrics"]
        else:
            print(f"\n[Compare] Running variant: {variant['name']} (attention_type={v_slug})")
            hp = dict(override_hparams or {})
            hp["attention_type"] = variant["attention_type"]

            train_res = run_training(
                cfg=cfg,
                manifest_df=manifest_df,
                run_dir=v_dir / "training",
                override_hparams=hp,
                save_artifacts=True,
                cache_npy_path=cache_npy_path,
                cache_index=cache_index,
            )
            eval_res = run_test_evaluation(
                cfg=cfg,
                manifest_df=manifest_df,
                checkpoint_path=Path(train_res["checkpoint_path"]),
                out_dir=v_dir / "evaluation",
                cache_npy_path=cache_npy_path,
                cache_index=cache_index,
            )
            best_epoch = train_res["best_epoch"]
            val_acc = train_res["best_val_metrics"].get("accuracy")
            m = eval_res["metrics"]
            _sync_variant_to_drive(v_dir, v_slug)

        rows.append({
            "model": variant["name"],
            "attention_type": v_slug,
            "best_epoch": best_epoch,
            "val_accuracy": val_acc,
            "test_accuracy": m["accuracy"],
            "test_precision_macro": m["precision_macro"],
            "test_recall_macro": m["recall_macro"],
            "test_f1_macro": m["f1_macro"],
            "test_roc_auc": m["roc_auc_ovr_macro"],
            "test_mae": m["mae"],
            "test_rmse": m["rmse"],
        })

    comp_df = pd.DataFrame(rows)
    comp_df.to_csv(comp_dir / "model_comparison.csv", index=False)
    with (comp_dir / "model_comparison.json").open("w", encoding="utf-8") as f:
        json.dump(rows, f, indent=2)

    fig, ax = plt.subplots(figsize=(9, 4.8))
    x = range(len(comp_df))
    width = 0.35
    ax.bar([i - width / 2 for i in x], comp_df["test_accuracy"], width=width, label="Test Accuracy")
    ax.bar([i + width / 2 for i in x], comp_df["test_f1_macro"], width=width, label="Test Macro F1")
    ax.set_xticks(list(x))
    ax.set_xticklabels(comp_df["model"], rotation=15, ha="right")
    ax.set_ylim(0.0, 1.05)
    ax.set_ylabel("Score")
    ax.set_title("Ablation Comparison on Unseen Test Split")
    ax.legend()
    ax.grid(axis="y", alpha=0.3)
    plt.tight_layout()
    plt.savefig(comp_dir / "model_comparison.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    drive_out = os.environ.get("COLAB_DRIVE_OUTPUTS_DIR")
    if drive_out:
        target_comp = Path(drive_out) / "comparison"
        target_comp.mkdir(parents=True, exist_ok=True)
        for fname in ("model_comparison.csv", "model_comparison.json", "model_comparison.png"):
            shutil.copy2(comp_dir / fname, target_comp / fname)

    return comp_df
