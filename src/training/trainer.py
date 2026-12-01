"""Module 6: Multi-task training and validation engine with checkpoints, early stopping, and plots."""

import json
import random
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from tqdm import tqdm

from src.data.dataset import build_dataloaders, build_preprocessed_cache, compute_class_weights
from src.models.densenet_dual_attention import DenseNet121DualAttention
from src.models.losses import MultiTaskChestXrayLoss
from src.preprocessing.pipeline import (
    ChestXrayPreprocessor,
    PreprocessingConfig,
    medical_train_augment,
)
from .metrics import compute_classification_metrics, compute_regression_metrics


def set_seed(seed: int = 42) -> None:
    """Fix random seeds across Python, NumPy, and PyTorch."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def build_optimizer(
    model: nn.Module,
    name: str,
    lr: float,
    weight_decay: float,
) -> torch.optim.Optimizer:
    name_l = name.lower()
    if name_l == "adamw":
        return torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    if name_l == "adam":
        return torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
    if name_l == "sgd":
        return torch.optim.SGD(model.parameters(), lr=lr, momentum=0.9, weight_decay=weight_decay)
    raise ValueError(f"Unsupported optimizer: {name}")


def build_scheduler(
    optimizer: torch.optim.Optimizer,
    name: str,
    epochs: int,
) -> Any:
    name_l = name.lower()
    if name_l == "reducelronplateau":
        return torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer, mode="max", factor=0.5, patience=2
        )
    if name_l == "cosineannealinglr":
        return torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(epochs, 1))
    raise ValueError(f"Unsupported scheduler: {name}")


def train_one_epoch(
    model: DenseNet121DualAttention,
    loader: DataLoader,
    criterion: MultiTaskChestXrayLoss,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
    class_names: List[str],
    scaler: Optional[torch.amp.GradScaler] = None,
    use_amp: bool = False,
) -> Dict[str, Any]:
    """Run one training epoch and return separate training losses & metrics."""
    model.train()
    total_loss_sum = 0.0
    cls_loss_sum = 0.0
    sev_loss_sum = 0.0
    n_samples = 0

    all_true, all_pred, all_prob = [], [], []
    all_sev_true, all_sev_pred, all_sev_mask = [], [], []

    for batch in tqdm(loader, desc="Train", leave=False):
        images = batch["image"].to(device, non_blocking=True)
        labels = batch["label"].to(device, non_blocking=True)
        sev_targets = batch["severity"].to(device, non_blocking=True)
        sev_masks = batch["severity_mask"].to(device, non_blocking=True)

        optimizer.zero_grad(set_to_none=True)
        amp_enabled = use_amp and device.type == "cuda"
        with torch.amp.autocast(device_type=device.type, enabled=amp_enabled):
            out = model(images)
            loss, stats = criterion(
                out["logits"], out["severity"], labels, sev_targets, sev_masks
            )

        if scaler is not None and amp_enabled:
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
        else:
            loss.backward()
            optimizer.step()

        bs = images.size(0)
        n_samples += bs
        total_loss_sum += stats["total"] * bs
        cls_loss_sum += stats["cls"] * bs
        sev_loss_sum += stats["sev"] * bs

        probs = out["probs"].detach().cpu().numpy()
        preds = np.argmax(probs, axis=-1)
        all_prob.append(probs)
        all_pred.extend(preds.tolist())
        all_true.extend(labels.detach().cpu().tolist())
        all_sev_true.extend(sev_targets.detach().cpu().tolist())
        all_sev_pred.extend(out["severity"].detach().cpu().tolist())
        all_sev_mask.extend(sev_masks.detach().cpu().tolist())

    cls_metrics = compute_classification_metrics(
        all_true, all_pred, np.vstack(all_prob), class_names
    )
    reg_metrics = compute_regression_metrics(all_sev_true, all_sev_pred, all_sev_mask)

    return {
        "loss": total_loss_sum / max(n_samples, 1),
        "cls_loss": cls_loss_sum / max(n_samples, 1),
        "sev_loss": sev_loss_sum / max(n_samples, 1),
        "accuracy": cls_metrics["accuracy"],
        "f1_macro": cls_metrics["f1_macro"],
        "mae": reg_metrics["mae"],
        "rmse": reg_metrics["rmse"],
        "has_severity_gt": reg_metrics["has_severity_gt"],
    }


@torch.no_grad()
def evaluate_loader(
    model: DenseNet121DualAttention,
    loader: DataLoader,
    criterion: MultiTaskChestXrayLoss,
    device: torch.device,
    class_names: List[str],
) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """Run validation or test evaluation without gradient updates."""
    model.eval()
    total_loss_sum = 0.0
    cls_loss_sum = 0.0
    sev_loss_sum = 0.0
    n_samples = 0

    all_true, all_pred, all_prob = [], [], []
    all_sev_true, all_sev_pred, all_sev_mask = [], [], []
    all_paths, all_pids = [], []

    for batch in tqdm(loader, desc="Eval", leave=False):
        images = batch["image"].to(device, non_blocking=True)
        labels = batch["label"].to(device, non_blocking=True)
        sev_targets = batch["severity"].to(device, non_blocking=True)
        sev_masks = batch["severity_mask"].to(device, non_blocking=True)

        out = model(images)
        _, stats = criterion(
            out["logits"], out["severity"], labels, sev_targets, sev_masks
        )

        bs = images.size(0)
        n_samples += bs
        total_loss_sum += stats["total"] * bs
        cls_loss_sum += stats["cls"] * bs
        sev_loss_sum += stats["sev"] * bs

        probs = out["probs"].detach().cpu().numpy()
        preds = np.argmax(probs, axis=-1)
        all_prob.append(probs)
        all_pred.extend(preds.tolist())
        all_true.extend(labels.detach().cpu().tolist())
        all_sev_true.extend(sev_targets.detach().cpu().tolist())
        all_sev_pred.extend(out["severity"].detach().cpu().tolist())
        all_sev_mask.extend(sev_masks.detach().cpu().tolist())
        all_paths.extend(batch["path"])
        all_pids.extend(batch["patient_id"])

    probs_np = np.vstack(all_prob)
    cls_metrics = compute_classification_metrics(all_true, all_pred, probs_np, class_names)
    reg_metrics = compute_regression_metrics(all_sev_true, all_sev_pred, all_sev_mask)

    summary = {
        "loss": total_loss_sum / max(n_samples, 1),
        "cls_loss": cls_loss_sum / max(n_samples, 1),
        "sev_loss": sev_loss_sum / max(n_samples, 1),
        **cls_metrics,
        **reg_metrics,
    }
    raw_outputs = {
        "y_true": all_true,
        "y_pred": all_pred,
        "y_prob": probs_np,
        "sev_true": all_sev_true,
        "sev_pred": all_sev_pred,
        "sev_mask": all_sev_mask,
        "paths": all_paths,
        "patient_ids": all_pids,
    }
    return summary, raw_outputs


def plot_training_curves(history_df: pd.DataFrame, out_dir: Path) -> None:
    """Save training vs validation loss and accuracy/MAE graphs."""
    out_dir.mkdir(parents=True, exist_ok=True)
    epochs = history_df["epoch"]

    # Loss curves (Total + Classification + Severity)
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.5))
    axes[0].plot(epochs, history_df["train_loss"], label="Train Total Loss", marker="o")
    axes[0].plot(epochs, history_df["val_loss"], label="Val Total Loss", marker="s")
    axes[0].set_title("Combined Multi-Task Loss")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Loss")
    axes[0].legend()
    axes[0].grid(alpha=0.3)

    axes[1].plot(epochs, history_df["train_cls_loss"], label="Train Cls Loss", marker="o")
    axes[1].plot(epochs, history_df["val_cls_loss"], label="Val Cls Loss", marker="s")
    axes[1].set_title("Disease Classification Loss")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Cross-Entropy Loss")
    axes[1].legend()
    axes[1].grid(alpha=0.3)

    axes[2].plot(epochs, history_df["train_sev_loss"], label="Train Sev Loss", marker="o")
    axes[2].plot(epochs, history_df["val_sev_loss"], label="Val Sev Loss", marker="s")
    axes[2].set_title("Masked Severity Regression Loss")
    axes[2].set_xlabel("Epoch")
    axes[2].set_ylabel("Regression Loss")
    axes[2].legend()
    axes[2].grid(alpha=0.3)

    plt.tight_layout()
    plt.savefig(out_dir / "loss_curves.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    # Metric curves (Accuracy & F1, plus MAE if severity GT exists)
    has_mae = history_df["val_mae"].notna().any()
    n_cols = 2 if has_mae else 1
    fig, axes = plt.subplots(1, n_cols, figsize=(7 * n_cols, 4.5))
    if n_cols == 1:
        axes = [axes]

    axes[0].plot(epochs, history_df["train_accuracy"], label="Train Accuracy", marker="o")
    axes[0].plot(epochs, history_df["val_accuracy"], label="Val Accuracy", marker="s")
    axes[0].plot(epochs, history_df["val_f1_macro"], label="Val Macro F1", linestyle="--")
    axes[0].set_title("Classification Accuracy & Macro F1")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Score")
    axes[0].set_ylim(0.0, 1.05)
    axes[0].legend()
    axes[0].grid(alpha=0.3)

    if has_mae:
        axes[1].plot(epochs, history_df["train_mae"], label="Train MAE", marker="o")
        axes[1].plot(epochs, history_df["val_mae"], label="Val MAE", marker="s")
        axes[1].set_title("Severity Regression MAE")
        axes[1].set_xlabel("Epoch")
        axes[1].set_ylabel("MAE")
        axes[1].legend()
        axes[1].grid(alpha=0.3)

    plt.tight_layout()
    plt.savefig(out_dir / "metric_curves.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


def run_training(
    cfg: Dict[str, Any],
    manifest_df: pd.DataFrame,
    run_dir: Optional[Path] = None,
    override_hparams: Optional[Dict[str, Any]] = None,
    save_artifacts: bool = True,
    cache_npy_path: Optional[Path] = None,
    cache_index: Optional[Dict[str, int]] = None,
) -> Dict[str, Any]:
    """
    Train DenseNet121 Dual-Attention model on train split and validate on val split.
    Never touches test split during training or model selection.
    """
    seed = int(cfg["project"]["seed"])
    set_seed(seed)

    hp = dict(cfg["training"])
    if override_hparams:
        hp.update(override_hparams)

    model_cfg = dict(cfg["model"])
    if override_hparams and "dropout" in override_hparams:
        model_cfg["dropout"] = override_hparams["dropout"]
    if override_hparams and "attention_type" in override_hparams:
        model_cfg["attention_type"] = override_hparams["attention_type"]

    out_dir = Path(run_dir) if run_dir is not None else Path(cfg["data"]["outputs_dir"]) / "training"
    if save_artifacts:
        out_dir.mkdir(parents=True, exist_ok=True)

    train_df = manifest_df[manifest_df["split"] == "train"].copy()
    classes = (
        train_df[["label_idx", "label"]]
        .drop_duplicates()
        .sort_values("label_idx")["label"]
        .tolist()
    )
    num_classes = len(classes)

    prep_cfg = PreprocessingConfig(
        image_size=int(cfg["preprocessing"]["image_size"]),
        denoiser=cfg["preprocessing"]["denoiser"],
        enhancement=cfg["preprocessing"]["enhancement"],
        clahe_clip_limit=float(cfg["preprocessing"]["clahe_clip_limit"]),
        clahe_tile_grid=tuple(cfg["preprocessing"]["clahe_tile_grid"]),
        imagenet_mean=tuple(cfg["preprocessing"]["imagenet_mean"]),
        imagenet_std=tuple(cfg["preprocessing"]["imagenet_std"]),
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

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    loaders = build_dataloaders(
        manifest_df=manifest_df,
        preprocess_fn=preprocessor,
        train_augment_fn=medical_train_augment,
        batch_size=int(hp["batch_size"]),
        num_workers=int(hp["num_workers"]),
        mean=prep_cfg.imagenet_mean,
        std=prep_cfg.imagenet_std,
        pin_memory=(device.type == "cuda"),
        data_dir=data_dir,
        cache_npy_path=cache_npy_path,
        cache_index=cache_index,
    )

    model = DenseNet121DualAttention(
        num_classes=num_classes,
        pretrained=bool(model_cfg["pretrained"]),
        attention_type=model_cfg["attention_type"],
        attention_fusion=model_cfg["attention_fusion"],
        reduction_ratio=int(model_cfg["reduction_ratio"]),
        spatial_kernel_size=int(model_cfg["spatial_kernel_size"]),
        dropout=float(model_cfg["dropout"]),
        hidden_dim=int(model_cfg["hidden_dim"]),
    ).to(device)

    cls_weights = None
    if bool(hp.get("use_class_weights", True)):
        cls_weights = compute_class_weights(train_df, num_classes).to(device)

    criterion = MultiTaskChestXrayLoss(
        class_weights=cls_weights,
        cls_loss_weight=float(hp["cls_loss_weight"]),
        sev_loss_weight=float(hp["sev_loss_weight"]),
        sev_loss_type=hp["sev_loss_type"],
    )

    optimizer = build_optimizer(
        model,
        name=hp["optimizer"],
        lr=float(hp["lr"]),
        weight_decay=float(hp["weight_decay"]),
    )
    epochs = int(hp["epochs"])
    scheduler = build_scheduler(optimizer, name=hp["scheduler"], epochs=epochs)

    use_amp = bool(hp.get("use_amp", True)) and device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda") if use_amp else None

    patience = int(hp.get("early_stopping_patience", 7))
    best_score = -float("inf")
    best_val_metrics: Dict[str, Any] = {}
    best_epoch = 0
    no_improve_count = 0
    history_rows: List[Dict[str, Any]] = []

    for epoch in range(1, epochs + 1):
        t0 = time.time()
        train_stats = train_one_epoch(
            model, loaders["train"], criterion, optimizer, device, classes, scaler, use_amp
        )
        val_stats, _ = evaluate_loader(model, loaders["val"], criterion, device, classes)

        # Balanced composite validation objective: Accuracy + Macro-F1 (prevents majority-class bias)
        val_score = 0.5 * val_stats["accuracy"] + 0.5 * val_stats["f1_macro"]
        if val_stats["mae"] is not None:
            val_score = val_score - 0.05 * val_stats["mae"]

        if isinstance(scheduler, torch.optim.lr_scheduler.ReduceLROnPlateau):
            scheduler.step(val_score)
        else:
            scheduler.step()

        current_lr = float(optimizer.param_groups[0]["lr"])
        row = {
            "epoch": epoch,
            "lr": current_lr,
            "train_loss": train_stats["loss"],
            "train_cls_loss": train_stats["cls_loss"],
            "train_sev_loss": train_stats["sev_loss"],
            "train_accuracy": train_stats["accuracy"],
            "train_f1_macro": train_stats["f1_macro"],
            "train_mae": train_stats["mae"],
            "train_rmse": train_stats["rmse"],
            "val_loss": val_stats["loss"],
            "val_cls_loss": val_stats["cls_loss"],
            "val_sev_loss": val_stats["sev_loss"],
            "val_accuracy": val_stats["accuracy"],
            "val_precision_macro": val_stats["precision_macro"],
            "val_recall_macro": val_stats["recall_macro"],
            "val_f1_macro": val_stats["f1_macro"],
            "val_mae": val_stats["mae"],
            "val_rmse": val_stats["rmse"],
            "val_score": val_score,
        }
        history_rows.append(row)

        epoch_secs = time.time() - t0
        print(
            f"[Epoch {epoch:02d}/{epochs:02d}] ({epoch_secs:.1f}s) "
            f"Train Loss={train_stats['loss']:.4f} Acc={train_stats['accuracy']:.4f} | "
            f"Val Loss={val_stats['loss']:.4f} Acc={val_stats['accuracy']:.4f} F1={val_stats['f1_macro']:.4f}"
            + (f" MAE={val_stats['mae']:.4f}" if val_stats["mae"] is not None else "")
        )

        if val_score > best_score:
            best_score = val_score
            best_epoch = epoch
            best_val_metrics = {
                k: v for k, v in val_stats.items() if k != "per_class_report"
            }
            no_improve_count = 0
            if save_artifacts:
                torch.save(
                    {
                        "epoch": epoch,
                        "model_state_dict": model.state_dict(),
                        "class_names": classes,
                        "model_config": model_cfg,
                        "preprocessing_config": cfg["preprocessing"],
                        "severity_thresholds": cfg["data"].get("severity_thresholds"),
                        "best_val_score": best_score,
                        "val_metrics": val_stats,
                        "hparams": hp,
                    },
                    out_dir / "best_model.pt",
                )
        else:
            no_improve_count += 1
            if no_improve_count >= patience:
                print(f"Early stopping triggered at epoch {epoch} (best epoch: {best_epoch}).")
                break

    history_df = pd.DataFrame(history_rows)
    if save_artifacts:
        torch.save(
            {
                "epoch": len(history_rows),
                "model_state_dict": model.state_dict(),
                "class_names": classes,
                "model_config": model_cfg,
                "preprocessing_config": cfg["preprocessing"],
                "severity_thresholds": cfg["data"].get("severity_thresholds"),
                "hparams": hp,
            },
            out_dir / "last_model.pt",
        )
        history_df.to_csv(out_dir / "training_history.csv", index=False)
        plot_training_curves(history_df, out_dir)
        summary_payload = {
            "device": str(device),
            "classes": classes,
            "best_epoch": best_epoch,
            "best_val_score": best_score,
            "best_val_metrics": best_val_metrics,
            "hparams": hp,
            "model_config": model_cfg,
        }
        with (out_dir / "training_summary.json").open("w", encoding="utf-8") as f:
            json.dump(summary_payload, f, indent=2)

    return {
        "best_epoch": best_epoch,
        "best_val_score": best_score,
        "best_val_metrics": best_val_metrics,
        "history": history_df,
        "checkpoint_path": str(out_dir / "best_model.pt") if save_artifacts else None,
    }
