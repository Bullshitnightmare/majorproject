"""Unified CLI entrypoint for audit, preprocessing preview, HPA, training, testing, comparison, and Grad-CAM."""

import argparse
import json
from pathlib import Path
import sys

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import load_config
from src.data.audit import run_dataset_audit
from src.data.dataset import _resolve_image_path, build_preprocessed_cache
from src.data.io import load_medical_image
from src.models.densenet_dual_attention import DenseNet121DualAttention
from src.models.gradcam import GradCAMExplainer
from src.preprocessing.pipeline import (
    ChestXrayPreprocessor,
    PreprocessingConfig,
    compare_denoisers,
    save_preprocessing_comparison,
)
from src.training.compare import run_model_comparison
from src.training.evaluate import run_test_evaluation
from src.training.hpa import run_hpa_study
from src.training.trainer import run_training


def _load_or_run_audit(cfg: dict) -> pd.DataFrame:
    manifest_path = Path(cfg["data"]["manifest_path"])
    if manifest_path.exists():
        return pd.read_csv(manifest_path)
    df, _ = run_dataset_audit(
        data_dir=Path(cfg["data"]["data_dir"]),
        outputs_dir=Path(cfg["data"]["outputs_dir"]),
        class_folder_map=cfg["data"].get("class_folder_map"),
        split_ratios=cfg["data"].get("split_ratios"),
        severity_annotations_csv=cfg["data"].get("severity_annotations_csv"),
        quarantine_cross_class_duplicates=bool(
            cfg["data"].get("quarantine_cross_class_duplicates", True)
        ),
        seed=int(cfg["project"]["seed"]),
    )
    return df


def cmd_audit(cfg: dict) -> pd.DataFrame:
    df, summary = run_dataset_audit(
        data_dir=Path(cfg["data"]["data_dir"]),
        outputs_dir=Path(cfg["data"]["outputs_dir"]),
        class_folder_map=cfg["data"].get("class_folder_map"),
        split_ratios=cfg["data"].get("split_ratios"),
        severity_annotations_csv=cfg["data"].get("severity_annotations_csv"),
        quarantine_cross_class_duplicates=bool(
            cfg["data"].get("quarantine_cross_class_duplicates", True)
        ),
        seed=int(cfg["project"]["seed"]),
    )
    print(json.dumps(summary, indent=2))
    return df


def cmd_preprocess(cfg: dict, df: pd.DataFrame) -> None:
    out_dir = Path(cfg["data"]["outputs_dir"]) / "preprocessing"
    out_dir.mkdir(parents=True, exist_ok=True)
    data_dir = Path(cfg["data"]["data_dir"])
    included = df[df["split"] != "excluded"]

    sample_paths = []
    sample_labels = []
    denoiser_rows = []
    for cls_name, group in included.groupby("label"):
        row = group.iloc[0]
        p = _resolve_image_path(row, data_dir)
        sample_paths.append(p)
        sample_labels.append(cls_name)
        rgb, _ = load_medical_image(p)
        for m in compare_denoisers(rgb, image_size=int(cfg["preprocessing"]["image_size"])):
            m["class"] = cls_name
            denoiser_rows.append(m)

    prep_cfg = PreprocessingConfig(
        image_size=int(cfg["preprocessing"]["image_size"]),
        denoiser=cfg["preprocessing"]["denoiser"],
        enhancement=cfg["preprocessing"]["enhancement"],
        clahe_clip_limit=float(cfg["preprocessing"]["clahe_clip_limit"]),
        clahe_tile_grid=tuple(cfg["preprocessing"]["clahe_tile_grid"]),
        imagenet_mean=tuple(cfg["preprocessing"]["imagenet_mean"]),
        imagenet_std=tuple(cfg["preprocessing"]["imagenet_std"]),
    )
    fig_path = save_preprocessing_comparison(
        sample_paths, sample_labels, out_dir / "preprocessing_comparison.png", prep_cfg
    )
    den_df = pd.DataFrame(denoiser_rows)
    den_df.to_csv(out_dir / "denoiser_comparison.csv", index=False)
    print(f"Saved preprocessing visualization to {fig_path}")
    print(den_df.to_string(index=False))

    if len(included) >= 20:
        cache_dir = Path(cfg["data"]["outputs_dir"]) / ".preprocessed_cache"
        npy_path, _ = build_preprocessed_cache(
            manifest_df=df,
            preprocess_fn=ChestXrayPreprocessor(prep_cfg),
            cache_dir=cache_dir,
            data_dir=data_dir,
        )
        print(f"Preprocessed cache ready at {npy_path}")


def cmd_gradcam(cfg: dict, df: pd.DataFrame, checkpoint_path: Path) -> None:
    """Generate Grad-CAM visual gallery across unseen test samples for each disease class."""
    out_dir = Path(cfg["data"]["outputs_dir"]) / "gradcam_samples"
    out_dir.mkdir(parents=True, exist_ok=True)
    data_dir = Path(cfg["data"]["data_dir"])

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt = torch.load(checkpoint_path, map_location=device, weights_only=False)
    class_names = ckpt["class_names"]
    model_cfg = ckpt["model_config"]
    prep_dict = ckpt["preprocessing_config"]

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
    model.eval()
    explainer = GradCAMExplainer(model)

    test_df = df[df["split"] == "test"]
    rows = []
    for cls_name in class_names:
        sub = test_df[test_df["label"] == cls_name]
        if not sub.empty:
            rows.append(sub.iloc[0])

    fig, axes = plt.subplots(len(rows), 3, figsize=(12, 4 * len(rows)))
    if len(rows) == 1:
        axes = np.expand_dims(axes, axis=0)

    for idx, row in enumerate(rows):
        p = _resolve_image_path(row, data_dir)
        rgb, _ = load_medical_image(p)
        stages = preprocessor.process_stages(rgb)
        norm = preprocessor.to_normalized_float(stages["final_rgb"])
        tensor = torch.from_numpy(np.transpose(norm, (2, 0, 1)).copy()).unsqueeze(0).to(device)
        with torch.no_grad():
            out = model(tensor)
            probs = out["probs"][0].cpu().numpy()
        pred_idx = int(np.argmax(probs))
        pred_cls = class_names[pred_idx]
        conf = float(probs[pred_idx]) * 100.0
        cam_cls = explainer.generate(tensor, stages["final_rgb"], target_head="classification", target_class=pred_idx)
        cam_sev = explainer.generate(tensor, stages["final_rgb"], target_head="severity")

        axes[idx, 0].imshow(stages["final_rgb"])
        axes[idx, 0].set_title(f"True: {row['label']}\nPreprocessed ({p.name})")
        axes[idx, 0].axis("off")

        axes[idx, 1].imshow(cam_cls)
        axes[idx, 1].set_title(f"Grad-CAM (Cls)\nPred: {pred_cls} ({conf:.1f}%)")
        axes[idx, 1].axis("off")

        axes[idx, 2].imshow(cam_sev)
        axes[idx, 2].set_title("Grad-CAM (Severity Head)")
        axes[idx, 2].axis("off")

    plt.tight_layout()
    gallery_path = out_dir / "gradcam_gallery.png"
    plt.savefig(gallery_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved Grad-CAM test gallery to {gallery_path}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Chronic Lung Disease Multi-Task Pipeline")
    parser.add_argument(
        "command",
        choices=["audit", "preprocess", "hpa", "train", "test", "compare", "gradcam", "all"],
        help="Pipeline stage to execute",
    )
    parser.add_argument("--config", default="configs/default.yaml", help="Path to YAML config")
    parser.add_argument("--use-best-hparams", action="store_true", help="Load outputs/hpa/best_hparams.json")
    parser.add_argument("--epochs", type=int, default=None, help="Override training epochs")
    parser.add_argument("--n-trials", type=int, default=None, help="Override Optuna HPA trials")
    parser.add_argument("--checkpoint", default=None, help="Checkpoint path for 'test' or 'gradcam'")
    args = parser.parse_args()

    cfg = load_config(args.config)
    if args.epochs is not None:
        cfg["training"]["epochs"] = args.epochs
    if args.n_trials is not None:
        cfg["hpa"]["n_trials"] = args.n_trials

    best_hp = None
    best_hp_path = Path(cfg["data"]["outputs_dir"]) / "hpa" / "best_hparams.json"
    if args.use_best_hparams and best_hp_path.exists():
        with best_hp_path.open("r", encoding="utf-8") as f:
            best_hp = json.load(f).get("best_params", {})
        print(f"Loaded best hyperparameters from {best_hp_path}: {best_hp}")

    if args.command == "audit":
        cmd_audit(cfg)
    elif args.command == "preprocess":
        df = _load_or_run_audit(cfg)
        cmd_preprocess(cfg, df)
    elif args.command == "hpa":
        df = _load_or_run_audit(cfg)
        res = run_hpa_study(cfg, df)
        print("HPA Best Result:", json.dumps(res, indent=2))
    elif args.command == "train":
        df = _load_or_run_audit(cfg)
        res = run_training(cfg, df, override_hparams=best_hp)
        print(f"Best Epoch: {res['best_epoch']}, Best Val Score: {res['best_val_score']:.4f}")
    elif args.command == "test":
        df = _load_or_run_audit(cfg)
        ckpt = Path(args.checkpoint) if args.checkpoint else Path(cfg["data"]["outputs_dir"]) / "training" / "best_model.pt"
        report = run_test_evaluation(cfg, df, checkpoint_path=ckpt)
        print("Test Evaluation Summary:", json.dumps(report["metrics"], indent=2))
    elif args.command == "compare":
        df = _load_or_run_audit(cfg)
        comp_df = run_model_comparison(cfg, df, override_hparams=best_hp)
        print(comp_df.to_string(index=False))
    elif args.command == "gradcam":
        df = _load_or_run_audit(cfg)
        ckpt = Path(args.checkpoint) if args.checkpoint else Path(cfg["data"]["outputs_dir"]) / "training" / "best_model.pt"
        cmd_gradcam(cfg, df, checkpoint_path=ckpt)
    elif args.command == "all":
        df = cmd_audit(cfg)
        cmd_preprocess(cfg, df)
        hpa_res = run_hpa_study(cfg, df)
        best_hp = hpa_res["best_params"]
        train_res = run_training(cfg, df, override_hparams=best_hp)
        run_test_evaluation(cfg, df, checkpoint_path=Path(train_res["checkpoint_path"]))
        cmd_gradcam(cfg, df, checkpoint_path=Path(train_res["checkpoint_path"]))
        run_model_comparison(cfg, df, override_hparams=best_hp)


if __name__ == "__main__":
    main()
