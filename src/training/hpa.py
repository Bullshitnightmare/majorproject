"""Module 7: Optuna Hyperparameter Optimization using strictly validation metrics."""

import json
import os
import shutil
from pathlib import Path
from typing import Any, Dict, Optional

import matplotlib.pyplot as plt
import optuna
import pandas as pd

from src.data.dataset import build_preprocessed_cache
from src.preprocessing.pipeline import ChestXrayPreprocessor, PreprocessingConfig
from .trainer import run_training


def _sync_hpa_to_drive(save_dir: Path) -> None:
    drive_out = os.environ.get("COLAB_DRIVE_OUTPUTS_DIR")
    if not drive_out:
        return
    target = Path(drive_out) / "hpa"
    target.mkdir(parents=True, exist_ok=True)
    for fname in ("optuna_study.db", "optuna_trials.csv", "best_hparams.json", "hpa_optimization_history.png"):
        src = save_dir / fname
        if src.exists():
            shutil.copy2(src, target / fname)


def run_hpa_study(
    cfg: Dict[str, Any],
    manifest_df: pd.DataFrame,
    out_dir: Optional[Path] = None,
) -> Dict[str, Any]:
    """
    Run Optuna HPA optimizing lr, batch_size, weight_decay, dropout, optimizer,
    and classification/severity loss weights strictly on validation split.
    Resumable via SQLite storage and incremental Drive backup.
    """
    hpa_cfg = cfg["hpa"]
    save_dir = Path(out_dir) if out_dir is not None else Path(cfg["data"]["outputs_dir"]) / "hpa"
    save_dir.mkdir(parents=True, exist_ok=True)

    # Ensure test split is never touched inside HPA
    train_val_df = manifest_df[manifest_df["split"].isin(["train", "val"])].copy()

    # Build/reuse deterministic 224x224 preprocessed cache once across all Optuna trials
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

    def objective(trial: optuna.Trial) -> float:
        trial_hparams = {
            "epochs": int(hpa_cfg["epochs_per_trial"]),
            "lr": trial.suggest_float("lr", 3e-5, 1e-3, log=True),
            "batch_size": trial.suggest_categorical("batch_size", [16, 32, 64]),
            "weight_decay": trial.suggest_float("weight_decay", 1e-6, 1e-2, log=True),
            "dropout": trial.suggest_float("dropout", 0.1, 0.5, step=0.05),
            "optimizer": trial.suggest_categorical("optimizer", ["AdamW", "Adam"]),
            "cls_loss_weight": trial.suggest_float("cls_loss_weight", 0.5, 2.0, step=0.25),
            "sev_loss_weight": trial.suggest_float("sev_loss_weight", 0.2, 2.0, step=0.2),
            "early_stopping_patience": max(3, int(hpa_cfg["epochs_per_trial"]) // 2),
        }

        result = run_training(
            cfg=cfg,
            manifest_df=train_val_df,
            override_hparams=trial_hparams,
            save_artifacts=False,
            cache_npy_path=cache_npy_path,
            cache_index=cache_index,
        )
        val_metrics = result["best_val_metrics"]
        trial.set_user_attr("val_accuracy", val_metrics.get("accuracy"))
        trial.set_user_attr("val_f1_macro", val_metrics.get("f1_macro"))
        trial.set_user_attr("val_mae", val_metrics.get("mae"))
        trial.set_user_attr("best_epoch", result["best_epoch"])
        return float(result["best_val_score"])

    sampler = optuna.samplers.TPESampler(seed=int(cfg["project"]["seed"]))
    db_path = (save_dir / "optuna_study.db").resolve()
    storage_url = f"sqlite:///{db_path.as_posix()}"
    study = optuna.create_study(
        study_name=hpa_cfg.get("study_name", "densenet121_dual_attention_hpa"),
        direction="maximize",
        sampler=sampler,
        storage=storage_url,
        load_if_exists=True,
    )

    def _save_progress() -> Optional[Dict[str, Any]]:
        trials_df = study.trials_dataframe()
        trials_df.to_csv(save_dir / "optuna_trials.csv", index=False)
        completed = trials_df[trials_df["state"] == "COMPLETE"]
        if completed.empty:
            _sync_hpa_to_drive(save_dir)
            return None
        best_payload = {
            "best_trial_number": int(study.best_trial.number),
            "best_val_score": float(study.best_value),
            "best_params": dict(study.best_params),
            "best_user_attrs": dict(study.best_trial.user_attrs),
            "n_trials": len(completed),
        }
        with (save_dir / "best_hparams.json").open("w", encoding="utf-8") as f:
            json.dump(best_payload, f, indent=2)
        _sync_hpa_to_drive(save_dir)
        return best_payload

    def _callback(_study: optuna.Study, _trial: optuna.trial.FrozenTrial) -> None:
        _save_progress()

    completed_trials = [t for t in study.trials if t.state == optuna.trial.TrialState.COMPLETE]
    target_trials = int(hpa_cfg["n_trials"])
    remaining_trials = max(0, target_trials - len(completed_trials))
    if len(completed_trials) > 0:
        print(
            f"[HPA] Resuming Optuna study: {len(completed_trials)}/{target_trials} trials already completed, "
            f"running {remaining_trials} remaining."
        )

    try:
        if remaining_trials > 0:
            study.optimize(
                objective,
                n_trials=remaining_trials,
                timeout=hpa_cfg.get("timeout_seconds"),
                callbacks=[_callback],
            )
    finally:
        best_payload = _save_progress()

    trials_df = study.trials_dataframe()
    if best_payload is None:
        raise RuntimeError("No Optuna trials completed.")

    # Save optimization progress plot
    completed = trials_df[trials_df["state"] == "COMPLETE"]
    if not completed.empty:
        fig, ax = plt.subplots(figsize=(8, 4.5))
        ax.plot(completed["number"], completed["value"], marker="o", label="Trial Val Score")
        ax.plot(
            completed["number"],
            completed["value"].cummax(),
            linestyle="--",
            color="crimson",
            label="Best So Far",
        )
        ax.set_title("Optuna Hyperparameter Optimization History (Validation Only)")
        ax.set_xlabel("Trial")
        ax.set_ylabel("Validation Objective")
        ax.legend()
        ax.grid(alpha=0.3)
        plt.tight_layout()
        plt.savefig(save_dir / "hpa_optimization_history.png", dpi=150, bbox_inches="tight")
        plt.close(fig)
        _sync_hpa_to_drive(save_dir)

    return best_payload
