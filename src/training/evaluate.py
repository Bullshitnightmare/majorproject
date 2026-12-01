"""Modules 8 & 9: Final unseen test-set evaluation, plots, and evaluation report."""

import json
from pathlib import Path
from typing import Any, Dict, List, Optional

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import torch
from sklearn.metrics import auc, roc_curve
from sklearn.preprocessing import label_binarize
from torch.utils.data import DataLoader

from src.data.dataset import ChestXrayMultiTaskDataset, build_preprocessed_cache
from src.models.densenet_dual_attention import DenseNet121DualAttention
from src.models.losses import MultiTaskChestXrayLoss
from src.preprocessing.pipeline import ChestXrayPreprocessor, PreprocessingConfig
from .metrics import score_to_severity_grade
from .trainer import evaluate_loader


def _plot_confusion_matrix(cm: List[List[int]], class_names: List[str], out_path: Path) -> None:
    fig, ax = plt.subplots(figsize=(7, 5.5))
    sns.heatmap(
        np.array(cm),
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=class_names,
        yticklabels=class_names,
        ax=ax,
    )
    ax.set_xlabel("Predicted Disease")
    ax.set_ylabel("Actual Disease")
    ax.set_title("Test Set Confusion Matrix")
    plt.tight_layout()
    plt.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def _plot_roc_curves(
    y_true: List[int],
    y_prob: np.ndarray,
    class_names: List[str],
    out_path: Path,
) -> None:
    n_classes = len(class_names)
    y_bin = label_binarize(y_true, classes=list(range(n_classes)))
    if n_classes == 2 and y_bin.shape[1] == 1:
        y_bin = np.hstack([1 - y_bin, y_bin])

    fig, ax = plt.subplots(figsize=(7, 5.5))
    for i, cname in enumerate(class_names):
        if len(np.unique(y_bin[:, i])) < 2:
            continue
        fpr, tpr, _ = roc_curve(y_bin[:, i], y_prob[:, i])
        roc_auc = auc(fpr, tpr)
        ax.plot(fpr, tpr, label=f"{cname} (AUC = {roc_auc:.3f})")

    ax.plot([0, 1], [0, 1], "k--", alpha=0.5)
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.set_title("Test Set ROC Curves (One-vs-Rest)")
    ax.legend(loc="lower right")
    ax.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def _plot_regression_eval(
    sev_true: List[float],
    sev_pred: List[float],
    sev_mask: List[bool],
    out_path: Path,
) -> bool:
    mask = np.asarray(sev_mask, dtype=bool)
    if int(mask.sum()) == 0:
        return False

    yt = np.asarray(sev_true, dtype=np.float64)[mask]
    yp = np.asarray(sev_pred, dtype=np.float64)[mask]
    residuals = yp - yt

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8))
    axes[0].scatter(yt, yp, alpha=0.65, edgecolors="k", linewidths=0.4)
    min_v = min(float(yt.min()), float(yp.min()))
    max_v = max(float(yt.max()), float(yp.max()))
    axes[0].plot([min_v, max_v], [min_v, max_v], "r--", label="Ideal y = x")
    axes[0].set_title("Predicted vs Actual Severity Score")
    axes[0].set_xlabel("Actual Severity Score")
    axes[0].set_ylabel("Predicted Severity Score")
    axes[0].legend()
    axes[0].grid(alpha=0.3)

    axes[1].hist(residuals, bins=25, color="steelblue", edgecolor="black", alpha=0.8)
    axes[1].axvline(0.0, color="crimson", linestyle="--")
    axes[1].set_title("Severity Prediction Residuals (Pred - Actual)")
    axes[1].set_xlabel("Residual Error")
    axes[1].set_ylabel("Count")
    axes[1].grid(alpha=0.3)

    plt.tight_layout()
    plt.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return True


def run_test_evaluation(
    cfg: Dict[str, Any],
    manifest_df: pd.DataFrame,
    checkpoint_path: Path,
    out_dir: Optional[Path] = None,
    cache_npy_path: Optional[Path] = None,
    cache_index: Optional[Dict[str, int]] = None,
) -> Dict[str, Any]:
    """Load best checkpoint and evaluate strictly on unseen test split."""
    save_dir = Path(out_dir) if out_dir is not None else Path(cfg["data"]["outputs_dir"]) / "evaluation"
    save_dir.mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt = torch.load(checkpoint_path, map_location=device, weights_only=False)

    class_names: List[str] = ckpt["class_names"]
    model_cfg = ckpt["model_config"]
    prep_dict = ckpt["preprocessing_config"]
    thresholds = ckpt.get("severity_thresholds") or cfg["data"].get("severity_thresholds")

    prep_cfg = PreprocessingConfig(
        image_size=int(prep_dict["image_size"]),
        denoiser=prep_dict["denoiser"],
        enhancement=prep_dict["enhancement"],
        clahe_clip_limit=float(prep_dict["clahe_clip_limit"]),
        clahe_tile_grid=tuple(prep_dict["clahe_tile_grid"]),
        imagenet_mean=tuple(prep_dict["imagenet_mean"]),
        imagenet_std=tuple(prep_dict["imagenet_std"]),
    )
    preprocessor = ChestXrayPreprocessor(prep_cfg)
    data_dir = Path(cfg["data"]["data_dir"])

    if cache_npy_path is None and len(manifest_df) >= 20:
        cache_dir = Path(cfg["data"]["outputs_dir"]) / ".preprocessed_cache"
        cache_npy_path, cache_index = build_preprocessed_cache(
            manifest_df=manifest_df,
            preprocess_fn=preprocessor,
            cache_dir=cache_dir,
            data_dir=data_dir,
        )

    test_df = manifest_df[manifest_df["split"] == "test"].reset_index(drop=True)
    if test_df.empty:
        raise RuntimeError("Test split is empty in manifest.csv")

    test_ds = ChestXrayMultiTaskDataset(
        df=test_df,
        preprocess_fn=preprocessor,
        augment_fn=None,
        mean=prep_cfg.imagenet_mean,
        std=prep_cfg.imagenet_std,
        data_dir=data_dir,
        cache_npy_path=cache_npy_path,
        cache_index=cache_index,
    )
    test_loader = DataLoader(
        test_ds,
        batch_size=int(cfg["training"]["batch_size"]),
        shuffle=False,
        num_workers=int(cfg["training"]["num_workers"]),
        pin_memory=(device.type == "cuda"),
    )

    model = DenseNet121DualAttention(
        num_classes=len(class_names),
        pretrained=False,
        attention_type=model_cfg["attention_type"],
        attention_fusion=model_cfg["attention_fusion"],
        reduction_ratio=int(model_cfg["reduction_ratio"]),
        spatial_kernel_size=int(model_cfg["spatial_kernel_size"]),
        dropout=float(model_cfg["dropout"]),
        hidden_dim=int(model_cfg["hidden_dim"]),
    ).to(device)
    model.load_state_dict(ckpt["model_state_dict"])

    criterion = MultiTaskChestXrayLoss(
        class_weights=None,
        cls_loss_weight=float(cfg["training"]["cls_loss_weight"]),
        sev_loss_weight=float(cfg["training"]["sev_loss_weight"]),
        sev_loss_type=cfg["training"]["sev_loss_type"],
    )

    test_metrics, raw = evaluate_loader(model, test_loader, criterion, device, class_names)

    # Build per-sample prediction table
    pred_rows = []
    for i in range(len(raw["y_true"])):
        pred_idx = int(raw["y_pred"][i])
        true_idx = int(raw["y_true"][i])
        sev_score = float(raw["sev_pred"][i])
        row = {
            "path": raw["paths"][i],
            "patient_id": raw["patient_ids"][i],
            "true_disease": class_names[true_idx],
            "predicted_disease": class_names[pred_idx],
            "confidence": float(raw["y_prob"][i, pred_idx]),
            "predicted_severity_score": sev_score,
            "severity_grade": score_to_severity_grade(sev_score, thresholds),
            "true_severity_score": float(raw["sev_true"][i]) if raw["sev_mask"][i] else None,
            "has_severity_gt": bool(raw["sev_mask"][i]),
        }
        for c_idx, cname in enumerate(class_names):
            row[f"prob_{cname}"] = float(raw["y_prob"][i, c_idx])
        pred_rows.append(row)

    pd.DataFrame(pred_rows).to_csv(save_dir / "test_predictions.csv", index=False)

    _plot_confusion_matrix(test_metrics["confusion_matrix"], class_names, save_dir / "confusion_matrix.png")
    _plot_roc_curves(raw["y_true"], raw["y_prob"], class_names, save_dir / "roc_curves.png")
    sev_plot_created = _plot_regression_eval(
        raw["sev_true"], raw["sev_pred"], raw["sev_mask"], save_dir / "severity_regression_plots.png"
    )

    report = {
        "checkpoint_path": str(checkpoint_path),
        "checkpoint_epoch": int(ckpt.get("epoch", -1)),
        "test_sample_count": len(test_df),
        "classes": class_names,
        "severity_thresholds_configured": bool(thresholds),
        "severity_regression_plot_generated": sev_plot_created,
        "metrics": test_metrics,
    }
    with (save_dir / "evaluation_report.json").open("w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    # Human-readable Markdown evaluation report
    md_lines = [
        "# Test Evaluation Report",
        "",
        f"- **Checkpoint**: `{checkpoint_path}` (epoch {report['checkpoint_epoch']})",
        f"- **Unseen Test Samples**: {report['test_sample_count']}",
        f"- **Disease Classes**: {', '.join(class_names)}",
        "",
        "## Classification Metrics",
        f"- **Accuracy**: {test_metrics['accuracy']:.4f}",
        f"- **Macro Precision**: {test_metrics['precision_macro']:.4f}",
        f"- **Macro Recall**: {test_metrics['recall_macro']:.4f}",
        f"- **Macro F1-Score**: {test_metrics['f1_macro']:.4f}",
        f"- **Weighted F1-Score**: {test_metrics['f1_weighted']:.4f}",
        f"- **Macro ROC-AUC (OvR)**: {test_metrics['roc_auc_ovr_macro']:.4f}"
        if test_metrics["roc_auc_ovr_macro"] is not None
        else "- **Macro ROC-AUC (OvR)**: N/A",
        "",
        "## Severity Regression Metrics",
    ]
    if test_metrics["has_severity_gt"]:
        md_lines.extend([
            f"- **Labeled Test Samples**: {test_metrics['valid_count']}",
            f"- **MAE**: {test_metrics['mae']:.4f}",
            f"- **RMSE**: {test_metrics['rmse']:.4f}",
        ])
    else:
        md_lines.append(
            "- **Status**: No ground-truth severity annotations present in dataset (`MAE: N/A`, `RMSE: N/A`)."
        )

    (save_dir / "evaluation_report.md").write_text("\n".join(md_lines), encoding="utf-8")
    return report
