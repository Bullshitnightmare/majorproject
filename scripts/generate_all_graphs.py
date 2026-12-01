"""
Offline Showcase Graph Generator for PROJECT
==========================================
Generates all publication-grade training, HPA, evaluation, calibration, and
ablation graphs locally on CPU from saved `outputs/` CSV/JSON artifacts.
Zero Colab re-run or GPU required.

Usage:
    python scripts/generate_all_graphs.py
    python scripts/generate_all_graphs.py --outputs-dir outputs --out-dir outputs/showcase_graphs
"""

import argparse
import json
from pathlib import Path
from typing import Dict, List, Optional

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.metrics import auc, average_precision_score, precision_recall_curve, roc_curve
from sklearn.preprocessing import label_binarize

sns.set_theme(style="whitegrid", context="notebook", palette="deep")
plt.rcParams.update({
    "figure.dpi": 150,
    "savefig.dpi": 300,
    "axes.titleweight": "bold",
    "axes.labelweight": "semibold",
})

VARIANT_ORDER = [
    ("none", "Vanilla DenseNet121"),
    ("channel", "+ Channel Attention"),
    ("spatial", "+ Spatial Attention"),
    ("dual", "+ Dual Attention (Proposed)"),
]

VARIANT_COLORS = {
    "none": "#64748b",
    "channel": "#0284c7",
    "spatial": "#d97706",
    "dual": "#059669",
}


def _save(fig: plt.Figure, path: Path, generated: List[Path]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    generated.append(path)
    print(f"[OK] Saved {path}")


def plot_dataset_audit(outputs_dir: Path, out_dir: Path, generated: List[Path]) -> None:
    audit_path = outputs_dir / "dataset_audit.json"
    if not audit_path.exists():
        print("[SKIP] dataset_audit.json not found")
        return

    audit = json.loads(audit_path.read_text(encoding="utf-8"))
    split_dist = audit.get("split_class_distribution", {})
    if not split_dist:
        return

    df_splits = pd.DataFrame(split_dist).T.loc[["train", "val", "test"]]
    classes = list(df_splits.columns)

    fig, axes = plt.subplots(1, 2, figsize=(14, 5.2), gridspec_kw={"width_ratios": [1.5, 1]})

    x = np.arange(len(classes))
    width = 0.25
    colors = {"train": "#2563eb", "val": "#f59e0b", "test": "#10b981"}
    for idx, split_name in enumerate(["train", "val", "test"]):
        vals = [int(df_splits.loc[split_name, c]) for c in classes]
        bars = axes[0].bar(x + (idx - 1) * width, vals, width=width, label=split_name.upper(), color=colors[split_name])
        for b in bars:
            h = b.get_height()
            axes[0].annotate(f"{int(h)}", (b.get_x() + b.get_width() / 2, h),
                             ha="center", va="bottom", fontsize=8, xytext=(0, 2), textcoords="offset points")

    axes[0].set_xticks(x)
    axes[0].set_xticklabels(classes, fontsize=10)
    axes[0].set_ylabel("Number of Images")
    axes[0].set_title(
        f"Patient-Grouped Split Distribution (Included: {audit['total_included_images']}, "
        f"Patients: {audit['unique_patients_included']}, Leakage: {sum(audit['patient_leakage_overlap'].values())})"
    )
    axes[0].legend()

    totals = [int(df_splits[c].sum()) for c in classes]
    axes[1].pie(
        totals,
        labels=[f"{c}\n({t})" for c, t in zip(classes, totals)],
        autopct="%1.1f%%",
        startangle=140,
        colors=sns.color_palette("Set2", len(classes)),
        wedgeprops={"edgecolor": "white", "linewidth": 1.5},
    )
    axes[1].set_title("Overall Class Proportions (Post-Deduplication)")

    fig.suptitle("Dataset Audit & Zero-Leakage Partitioning", fontsize=14, fontweight="bold", y=1.02)
    plt.tight_layout()
    _save(fig, out_dir / "01_dataset_split_distribution.png", generated)


def plot_hpa_analysis(outputs_dir: Path, out_dir: Path, generated: List[Path]) -> None:
    trials_path = outputs_dir / "hpa" / "optuna_trials.csv"
    if not trials_path.exists():
        print("[SKIP] hpa/optuna_trials.csv not found")
        return

    df = pd.read_csv(trials_path)
    df = df[df["state"] == "COMPLETE"].sort_values("number").reset_index(drop=True)
    if df.empty:
        return

    fig, axes = plt.subplots(1, 3, figsize=(17, 4.8))

    # Panel A: Optimization history
    axes[0].plot(df["number"], df["value"], marker="o", linewidth=1.8, color="#2563eb", label="Trial Val Score")
    axes[0].plot(df["number"], df["value"].cummax(), linestyle="--", linewidth=2.2, color="#dc2626", label="Best So Far")
    best_row = df.loc[df["value"].idxmax()]
    axes[0].scatter([best_row["number"]], [best_row["value"]], s=140, color="#16a34a", zorder=5, label=f"Best (#{int(best_row['number'])}: {best_row['value']:.4f})")
    axes[0].set_title("Optuna Validation Objective History")
    axes[0].set_xlabel("Trial Number")
    axes[0].set_ylabel("Validation Objective")
    axes[0].legend(fontsize=8)

    # Panel B: LR vs Val Score by Optimizer
    if "params_lr" in df.columns:
        opt_col = "params_optimizer" if "params_optimizer" in df.columns else None
        if opt_col:
            for opt_name, grp in df.groupby(opt_col):
                axes[1].scatter(grp["params_lr"], grp["value"], s=70, alpha=0.85, label=opt_name)
            axes[1].legend(fontsize=8)
        else:
            axes[1].scatter(df["params_lr"], df["value"], s=70, alpha=0.85)
        axes[1].set_xscale("log")
        axes[1].set_title("Learning Rate vs Validation Score")
        axes[1].set_xlabel("Learning Rate (log scale)")
        axes[1].set_ylabel("Validation Objective")

    # Panel C: Batch Size & Dropout vs Val Score
    if "params_dropout" in df.columns and "params_batch_size" in df.columns:
        for bs, grp in df.groupby("params_batch_size"):
            axes[2].scatter(grp["params_dropout"], grp["value"], s=80, alpha=0.85, label=f"BS={int(bs)}")
        axes[2].set_title("Dropout & Batch Size Exploration")
        axes[2].set_xlabel("Dropout Rate")
        axes[2].set_ylabel("Validation Objective")
        axes[2].legend(fontsize=8)

    fig.suptitle("Optuna Hyperparameter Optimization (HPA) Analysis", fontsize=14, fontweight="bold", y=1.02)
    plt.tight_layout()
    _save(fig, out_dir / "02_optuna_hpa_analysis.png", generated)


def plot_training_dynamics(outputs_dir: Path, out_dir: Path, generated: List[Path]) -> None:
    hist_path = outputs_dir / "training" / "training_history.csv"
    summary_path = outputs_dir / "training" / "training_summary.json"
    if not hist_path.exists():
        print("[SKIP] training/training_history.csv not found")
        return

    df = pd.read_csv(hist_path)
    best_epoch = None
    if summary_path.exists():
        best_epoch = json.loads(summary_path.read_text(encoding="utf-8")).get("best_epoch")

    # Graph 03: Loss & LR dynamics
    fig, axes = plt.subplots(1, 3, figsize=(17, 4.8))
    ep = df["epoch"]

    axes[0].plot(ep, df["train_loss"], marker="o", markersize=4, label="Train Total Loss", color="#2563eb")
    axes[0].plot(ep, df["val_loss"], marker="s", markersize=4, label="Val Total Loss", color="#dc2626")
    axes[0].set_title("Combined Multi-Task Loss")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Loss")

    axes[1].plot(ep, df["train_cls_loss"], marker="o", markersize=4, label="Train Cls Loss", color="#0284c7")
    axes[1].plot(ep, df["val_cls_loss"], marker="s", markersize=4, label="Val Cls Loss", color="#ea580c")
    axes[1].set_title("Classification Cross-Entropy Loss")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Cross-Entropy Loss")

    axes[2].plot(ep, df["lr"], marker="^", markersize=4, color="#7c3aed", label="Learning Rate")
    axes[2].set_yscale("log")
    axes[2].set_title("Learning Rate Schedule")
    axes[2].set_xlabel("Epoch")
    axes[2].set_ylabel("Learning Rate (log)")

    for ax in axes:
        if best_epoch is not None:
            ax.axvline(best_epoch, color="#16a34a", linestyle="--", alpha=0.75, label=f"Best Epoch ({best_epoch})")
        ax.legend(fontsize=8)

    fig.suptitle("DenseNet121 + Dual Attention — Training Loss & LR Dynamics", fontsize=14, fontweight="bold", y=1.02)
    plt.tight_layout()
    _save(fig, out_dir / "03_training_loss_and_lr_dynamics.png", generated)

    # Graph 04: Accuracy, Macro F1, Precision, Recall
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    axes[0].plot(ep, df["train_accuracy"], marker="o", markersize=4, label="Train Accuracy", color="#2563eb")
    axes[0].plot(ep, df["val_accuracy"], marker="s", markersize=4, label="Val Accuracy", color="#16a34a")
    axes[0].plot(ep, df["val_f1_macro"], linestyle="--", marker="^", markersize=4, label="Val Macro F1", color="#d97706")
    axes[0].set_ylim(0.0, 1.05)
    axes[0].set_title("Classification Accuracy & Macro F1")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Score")

    axes[1].plot(ep, df["val_precision_macro"], marker="o", markersize=4, label="Val Macro Precision", color="#0284c7")
    axes[1].plot(ep, df["val_recall_macro"], marker="s", markersize=4, label="Val Macro Recall", color="#9333ea")
    axes[1].plot(ep, df["val_f1_macro"], marker="^", markersize=4, label="Val Macro F1", color="#059669")
    axes[1].set_ylim(0.0, 1.05)
    axes[1].set_title("Validation Precision, Recall & F1 Progression")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Score")

    for ax in axes:
        if best_epoch is not None:
            ax.axvline(best_epoch, color="#dc2626", linestyle=":", alpha=0.8, label=f"Best Epoch ({best_epoch})")
        ax.legend(fontsize=8)

    fig.suptitle("Training & Validation Performance Metrics", fontsize=14, fontweight="bold", y=1.02)
    plt.tight_layout()
    _save(fig, out_dir / "04_training_accuracy_f1_precision_recall.png", generated)

    # Graph 05: Generalization Gap
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.6))
    acc_gap = df["train_accuracy"] - df["val_accuracy"]
    loss_gap = df["val_loss"] - df["train_loss"]
    axes[0].plot(ep, acc_gap, marker="o", color="#0f766e", label="Train Acc - Val Acc")
    axes[0].axhline(0.0, color="black", linestyle="--", alpha=0.5)
    axes[0].set_title("Accuracy Generalization Gap")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Accuracy Gap")
    axes[0].legend()

    axes[1].plot(ep, loss_gap, marker="s", color="#b91c1c", label="Val Loss - Train Loss")
    axes[1].axhline(0.0, color="black", linestyle="--", alpha=0.5)
    axes[1].set_title("Loss Generalization Gap")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Loss Gap")
    axes[1].legend()

    fig.suptitle("Generalization & Overfitting Diagnostic Curves", fontsize=14, fontweight="bold", y=1.02)
    plt.tight_layout()
    _save(fig, out_dir / "05_generalization_gap_analysis.png", generated)


def plot_evaluation_graphs(outputs_dir: Path, out_dir: Path, generated: List[Path]) -> None:
    eval_dir = outputs_dir / "evaluation"
    rep_path = eval_dir / "evaluation_report.json"
    pred_path = eval_dir / "test_predictions.csv"

    if rep_path.exists():
        rep = json.loads(rep_path.read_text(encoding="utf-8"))
        classes = rep["classes"]
        m = rep["metrics"]
        cm = np.array(m["confusion_matrix"], dtype=float)
        cm_norm = cm / np.maximum(cm.sum(axis=1, keepdims=True), 1.0) * 100.0

        # Graph 06: Raw + Normalized Confusion Matrix
        fig, axes = plt.subplots(1, 2, figsize=(14, 5.5))
        sns.heatmap(cm.astype(int), annot=True, fmt="d", cmap="Blues",
                    xticklabels=classes, yticklabels=classes, ax=axes[0], cbar_kws={"label": "Count"})
        axes[0].set_title("Confusion Matrix (Sample Counts)")
        axes[0].set_xlabel("Predicted Class")
        axes[0].set_ylabel("True Class")

        sns.heatmap(cm_norm, annot=True, fmt=".1f", cmap="Greens",
                    xticklabels=classes, yticklabels=classes, ax=axes[1], cbar_kws={"label": "Recall (%)"})
        axes[1].set_title("Confusion Matrix (Row-Normalized %)")
        axes[1].set_xlabel("Predicted Class")
        axes[1].set_ylabel("True Class")

        fig.suptitle(f"Unseen Test Evaluation (N={rep['test_sample_count']}, Acc={m['accuracy']:.3f}, Macro F1={m['f1_macro']:.3f})",
                     fontsize=14, fontweight="bold", y=1.02)
        plt.tight_layout()
        _save(fig, out_dir / "06_confusion_matrix_counts_and_normalized.png", generated)

        # Graph 07: Per-Class Precision / Recall / F1
        pcr = m.get("per_class_report", {})
        if all(c in pcr for c in classes):
            fig, ax = plt.subplots(figsize=(10.5, 5.2))
            x = np.arange(len(classes))
            w = 0.25
            precs = [pcr[c]["precision"] for c in classes]
            recs = [pcr[c]["recall"] for c in classes]
            f1s = [pcr[c]["f1-score"] for c in classes]
            supports = [int(pcr[c]["support"]) for c in classes]

            for offset, vals, lbl, col in [
                (-w, precs, "Precision", "#2563eb"),
                (0, recs, "Recall", "#f59e0b"),
                (w, f1s, "F1-Score", "#10b981"),
            ]:
                bars = ax.bar(x + offset, vals, width=w, label=lbl, color=col)
                for b in bars:
                    h = b.get_height()
                    ax.annotate(f"{h:.2f}", (b.get_x() + b.get_width() / 2, h),
                                ha="center", va="bottom", fontsize=8, xytext=(0, 2), textcoords="offset points")

            ax.set_xticks(x)
            ax.set_xticklabels([f"{c}\n(n={n})" for c, n in zip(classes, supports)])
            ax.set_ylim(0.0, 1.12)
            ax.set_ylabel("Score")
            ax.set_title("Per-Class Precision, Recall & F1-Score on Unseen Test Split")
            ax.legend()
            plt.tight_layout()
            _save(fig, out_dir / "07_per_class_classification_metrics.png", generated)

    if pred_path.exists():
        df = pd.read_csv(pred_path)
        prob_cols = [c for c in df.columns if c.startswith("prob_")]
        classes = [c.replace("prob_", "", 1) for c in prob_cols]
        if classes:
            class_to_idx = {c: i for i, c in enumerate(classes)}
            y_true = df["true_disease"].map(class_to_idx).values
            y_prob = df[prob_cols].values
            y_bin = label_binarize(y_true, classes=list(range(len(classes))))
            if len(classes) == 2 and y_bin.shape[1] == 1:
                y_bin = np.hstack([1 - y_bin, y_bin])

            # Graph 08: ROC + PR Curves
            fig, axes = plt.subplots(1, 2, figsize=(14, 5.5))
            for i, cname in enumerate(classes):
                if len(np.unique(y_bin[:, i])) < 2:
                    continue
                fpr, tpr, _ = roc_curve(y_bin[:, i], y_prob[:, i])
                roc_auc = auc(fpr, tpr)
                axes[0].plot(fpr, tpr, linewidth=2, label=f"{cname} (AUC = {roc_auc:.3f})")

                prec_c, rec_c, _ = precision_recall_curve(y_bin[:, i], y_prob[:, i])
                ap = average_precision_score(y_bin[:, i], y_prob[:, i])
                axes[1].plot(rec_c, prec_c, linewidth=2, label=f"{cname} (AP = {ap:.3f})")

            axes[0].plot([0, 1], [0, 1], "k--", alpha=0.5)
            axes[0].set_title("One-vs-Rest ROC Curves (Unseen Test Split)")
            axes[0].set_xlabel("False Positive Rate")
            axes[0].set_ylabel("True Positive Rate")
            axes[0].legend(loc="lower right", fontsize=9)

            axes[1].set_title("Precision-Recall Curves (Unseen Test Split)")
            axes[1].set_xlabel("Recall")
            axes[1].set_ylabel("Precision")
            axes[1].set_xlim(0.0, 1.02)
            axes[1].set_ylim(0.0, 1.05)
            axes[1].legend(loc="lower left", fontsize=9)

            plt.tight_layout()
            _save(fig, out_dir / "08_roc_and_precision_recall_curves.png", generated)

            # Graph 09: Confidence Distribution & Reliability Diagram
            df["is_correct"] = df["true_disease"] == df["predicted_disease"]
            fig, axes = plt.subplots(1, 2, figsize=(14, 5))
            corr = df[df["is_correct"]]["confidence"]
            wrong = df[~df["is_correct"]]["confidence"]
            axes[0].hist(corr, bins=15, alpha=0.7, color="#16a34a", label=f"Correct (n={len(corr)})", density=True)
            if not wrong.empty:
                axes[0].hist(wrong, bins=15, alpha=0.7, color="#dc2626", label=f"Incorrect (n={len(wrong)})", density=True)
            axes[0].set_title("Prediction Confidence Distribution")
            axes[0].set_xlabel("Predicted Class Confidence")
            axes[0].set_ylabel("Density")
            axes[0].legend()

            bins = np.linspace(0.0, 1.0, 11)
            bin_centers, emp_accs = [], []
            for b0, b1 in zip(bins[:-1], bins[1:]):
                mask = (df["confidence"] >= b0) & (df["confidence"] <= b1 if b1 == 1.0 else df["confidence"] < b1)
                if mask.sum() > 0:
                    bin_centers.append(float(df.loc[mask, "confidence"].mean()))
                    emp_accs.append(float(df.loc[mask, "is_correct"].mean()))
            axes[1].plot([0, 1], [0, 1], "k--", label="Perfect Calibration")
            axes[1].plot(bin_centers, emp_accs, marker="o", linewidth=2, color="#2563eb", label="Model Calibration")
            axes[1].set_title("Reliability / Calibration Curve")
            axes[1].set_xlabel("Mean Predicted Confidence")
            axes[1].set_ylabel("Empirical Accuracy")
            axes[1].set_xlim(0.0, 1.02)
            axes[1].set_ylim(0.0, 1.05)
            axes[1].legend()

            plt.tight_layout()
            _save(fig, out_dir / "09_confidence_and_calibration_analysis.png", generated)

        # Graph 10: Severity Regression Output Distribution
        if "predicted_severity_score" in df.columns:
            has_gt = bool(df["has_severity_gt"].any()) if "has_severity_gt" in df.columns else False
            fig, ax = plt.subplots(figsize=(9.5, 5))
            sns.boxplot(data=df, x="true_disease", y="predicted_severity_score", hue="true_disease", palette="Set2", legend=False, ax=ax, showfliers=False)
            sns.stripplot(data=df, x="true_disease", y="predicted_severity_score", color="#1e293b", alpha=0.35, size=3, ax=ax)
            title_suffix = "Calibrated" if has_gt else "Uncalibrated (No Severity GT in Dataset)"
            ax.set_title(f"Severity Head Raw Score Distribution — {title_suffix}")
            ax.set_xlabel("True Disease Class")
            ax.set_ylabel("Predicted Severity Score")
            plt.tight_layout()
            _save(fig, out_dir / "10_predicted_severity_distribution.png", generated)


def plot_ablation_graphs(outputs_dir: Path, out_dir: Path, generated: List[Path]) -> None:
    comp_dir = outputs_dir / "comparison"
    comp_csv = comp_dir / "model_comparison.csv"
    if not comp_csv.exists():
        print("[SKIP] comparison/model_comparison.csv not found")
        return

    comp_df = pd.read_csv(comp_csv)
    order_slugs = [s for s, _ in VARIANT_ORDER if s in set(comp_df["attention_type"])]
    comp_df["order"] = comp_df["attention_type"].apply(lambda s: order_slugs.index(s) if s in order_slugs else 99)
    comp_df = comp_df.sort_values("order").reset_index(drop=True)

    # Graph 11: Multi-Metric Ablation Bar Chart
    metrics_cols = [
        ("test_accuracy", "Accuracy"),
        ("test_precision_macro", "Precision"),
        ("test_recall_macro", "Recall"),
        ("test_f1_macro", "Macro F1"),
        ("test_roc_auc", "ROC-AUC"),
    ]
    avail_metrics = [(col, lbl) for col, lbl in metrics_cols if col in comp_df.columns and comp_df[col].notna().all()]
    if avail_metrics:
        fig, ax = plt.subplots(figsize=(12.5, 5.5))
        x = np.arange(len(comp_df))
        n_m = len(avail_metrics)
        w = 0.8 / n_m
        pal = sns.color_palette("tab10", n_m)
        for idx, (col, lbl) in enumerate(avail_metrics):
            offset = (idx - (n_m - 1) / 2) * w
            bars = ax.bar(x + offset, comp_df[col], width=w, label=lbl, color=pal[idx])
            for b in bars:
                h = b.get_height()
                ax.annotate(f"{h:.3f}", (b.get_x() + b.get_width() / 2, h),
                            ha="center", va="bottom", fontsize=7, rotation=90, xytext=(0, 3), textcoords="offset points")
        ax.set_xticks(x)
        ax.set_xticklabels(comp_df["model"], rotation=10, ha="right")
        ax.set_ylim(0.0, 1.24)
        ax.set_ylabel("Test Score")
        ax.set_title("Attention Ablation Study — Unseen Test Performance Comparison", pad=12)
        ax.legend(ncol=len(avail_metrics), loc="upper center", frameon=True, fontsize=9)
        plt.tight_layout()
        _save(fig, out_dir / "11_ablation_metrics_comparison.png", generated)

    # Graph 12: Multi-Model Learning Curves Overlay
    histories: Dict[str, pd.DataFrame] = {}
    for slug, _ in VARIANT_ORDER:
        hp = comp_dir / slug / "training" / "training_history.csv"
        if hp.exists():
            histories[slug] = pd.read_csv(hp)

    if len(histories) >= 2:
        fig, axes = plt.subplots(1, 2, figsize=(14.5, 5.2))
        for slug, label in VARIANT_ORDER:
            if slug not in histories:
                continue
            hdf = histories[slug]
            col = VARIANT_COLORS[slug]
            axes[0].plot(hdf["epoch"], hdf["val_accuracy"], marker="o", markersize=3.5, linewidth=2, color=col, label=label)
            axes[1].plot(hdf["epoch"], hdf["val_loss"], marker="s", markersize=3.5, linewidth=2, color=col, label=label)
        axes[0].set_title("Validation Accuracy Comparison Across Epochs")
        axes[0].set_xlabel("Epoch")
        axes[0].set_ylabel("Validation Accuracy")
        axes[0].set_ylim(0.0, 1.05)
        axes[0].legend(fontsize=8)

        axes[1].set_title("Validation Loss Comparison Across Epochs")
        axes[1].set_xlabel("Epoch")
        axes[1].set_ylabel("Validation Loss")
        axes[1].legend(fontsize=8)

        fig.suptitle("Ablation Learning Curves Overlay", fontsize=14, fontweight="bold", y=1.02)
        plt.tight_layout()
        _save(fig, out_dir / "12_ablation_learning_curves_overlay.png", generated)

    # Graph 13: Radar Chart
    if len(avail_metrics) >= 3 and len(comp_df) >= 2:
        labels = [lbl for _, lbl in avail_metrics]
        angles = np.linspace(0, 2 * np.pi, len(labels), endpoint=False).tolist()
        angles += angles[:1]
        fig, ax = plt.subplots(figsize=(7, 7), subplot_kw={"polar": True})
        for _, row in comp_df.iterrows():
            slug = row["attention_type"]
            vals = [float(row[col]) for col, _ in avail_metrics]
            vals += vals[:1]
            ax.plot(angles, vals, linewidth=2.2, label=row["model"], color=VARIANT_COLORS.get(slug))
            ax.fill(angles, vals, alpha=0.10, color=VARIANT_COLORS.get(slug))
        ax.set_thetagrids(np.degrees(angles[:-1]), labels, fontsize=10)
        ax.set_ylim(0.0, 1.0)
        ax.set_title("Multi-Metric Radar Profile Across Attention Variants", pad=26)
        ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.08), ncol=2, fontsize=9, frameon=True)
        plt.tight_layout()
        _save(fig, out_dir / "13_ablation_radar_chart.png", generated)

    # Graph 14: Per-Class F1 Heatmap Across Models
    f1_matrix = {}
    classes_ref: Optional[List[str]] = None
    for slug, label in VARIANT_ORDER:
        ep = comp_dir / slug / "evaluation" / "evaluation_report.json"
        if not ep.exists():
            continue
        rep = json.loads(ep.read_text(encoding="utf-8"))
        classes_ref = rep["classes"]
        pcr = rep["metrics"].get("per_class_report", {})
        f1_matrix[label] = [pcr[c]["f1-score"] for c in classes_ref if c in pcr]

    if f1_matrix and classes_ref and all(len(v) == len(classes_ref) for v in f1_matrix.values()):
        hm_df = pd.DataFrame(f1_matrix, index=classes_ref).T
        fig, ax = plt.subplots(figsize=(9.5, 4.8))
        sns.heatmap(hm_df, annot=True, fmt=".3f", cmap="YlGnBu", vmin=0.0, vmax=1.0, ax=ax,
                    cbar_kws={"label": "F1-Score"})
        ax.set_title("Per-Class F1-Score Heatmap Across Ablation Models")
        ax.set_xlabel("Disease Class")
        ax.set_ylabel("Model Variant")
        plt.tight_layout()
        _save(fig, out_dir / "14_ablation_per_class_f1_heatmap.png", generated)

    # Graph 15: Macro ROC Overlay Across Models
    roc_data = {}
    for slug, label in VARIANT_ORDER:
        pp = comp_dir / slug / "evaluation" / "test_predictions.csv"
        if not pp.exists():
            continue
        pdf = pd.read_csv(pp)
        prob_cols = [c for c in pdf.columns if c.startswith("prob_")]
        classes = [c.replace("prob_", "", 1) for c in prob_cols]
        c_idx = {c: i for i, c in enumerate(classes)}
        yt = pdf["true_disease"].map(c_idx).values
        yp = pdf[prob_cols].values
        yb = label_binarize(yt, classes=list(range(len(classes))))
        all_fpr = np.linspace(0, 1, 200)
        mean_tpr = np.zeros_like(all_fpr)
        valid_c = 0
        for i in range(len(classes)):
            if len(np.unique(yb[:, i])) < 2:
                continue
            fpr, tpr, _ = roc_curve(yb[:, i], yp[:, i])
            mean_tpr += np.interp(all_fpr, fpr, tpr)
            valid_c += 1
        if valid_c > 0:
            mean_tpr /= valid_c
            roc_data[slug] = (label, all_fpr, mean_tpr, auc(all_fpr, mean_tpr))

    if len(roc_data) >= 2:
        fig, ax = plt.subplots(figsize=(8, 6))
        for slug, (label, fpr, tpr, m_auc) in roc_data.items():
            ax.plot(fpr, tpr, linewidth=2.2, color=VARIANT_COLORS.get(slug), label=f"{label} (Macro AUC = {m_auc:.3f})")
        ax.plot([0, 1], [0, 1], "k--", alpha=0.5)
        ax.set_title("Macro-Average ROC Curve Comparison Across Attention Variants")
        ax.set_xlabel("False Positive Rate")
        ax.set_ylabel("True Positive Rate")
        ax.legend(loc="lower right", fontsize=9)
        plt.tight_layout()
        _save(fig, out_dir / "15_ablation_roc_overlay.png", generated)


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate all showcase graphs offline from saved outputs/")
    parser.add_argument("--outputs-dir", default="outputs", help="Path to outputs directory")
    parser.add_argument("--out-dir", default="outputs/showcase_graphs", help="Destination folder for PNG charts")
    args = parser.parse_args()

    outputs_dir = Path(args.outputs_dir)
    out_dir = Path(args.out_dir)
    generated: List[Path] = []

    plot_dataset_audit(outputs_dir, out_dir, generated)
    plot_hpa_analysis(outputs_dir, out_dir, generated)
    plot_training_dynamics(outputs_dir, out_dir, generated)
    plot_evaluation_graphs(outputs_dir, out_dir, generated)
    plot_ablation_graphs(outputs_dir, out_dir, generated)

    print(f"\nDone! Generated {len(generated)} showcase graph(s) in {out_dir.resolve()}")


if __name__ == "__main__":
    main()
