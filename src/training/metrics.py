"""Evaluation metrics for disease classification, masked severity regression, and threshold grading."""

from typing import Any, Dict, List, Optional, Sequence
import numpy as np
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    mean_absolute_error,
    precision_recall_fscore_support,
    roc_auc_score,
    root_mean_squared_error,
)


def compute_classification_metrics(
    y_true: Sequence[int],
    y_pred: Sequence[int],
    y_prob: Optional[np.ndarray],
    class_names: List[str],
) -> Dict[str, Any]:
    """Compute accuracy, precision, recall, F1-score, confusion matrix, and optional ROC-AUC."""
    y_true_arr = np.asarray(y_true, dtype=int)
    y_pred_arr = np.asarray(y_pred, dtype=int)
    labels = list(range(len(class_names)))

    acc = float(accuracy_score(y_true_arr, y_pred_arr))
    prec_macro, rec_macro, f1_macro, _ = precision_recall_fscore_support(
        y_true_arr, y_pred_arr, labels=labels, average="macro", zero_division=0
    )
    prec_wt, rec_wt, f1_wt, _ = precision_recall_fscore_support(
        y_true_arr, y_pred_arr, labels=labels, average="weighted", zero_division=0
    )
    cm = confusion_matrix(y_true_arr, y_pred_arr, labels=labels).tolist()
    per_class = classification_report(
        y_true_arr,
        y_pred_arr,
        labels=labels,
        target_names=class_names,
        output_dict=True,
        zero_division=0,
    )

    roc_auc: Optional[float] = None
    if y_prob is not None and len(np.unique(y_true_arr)) > 1:
        try:
            if len(class_names) == 2:
                roc_auc = float(roc_auc_score(y_true_arr, y_prob[:, 1]))
            else:
                roc_auc = float(roc_auc_score(y_true_arr, y_prob, multi_class="ovr", average="macro"))
        except Exception:
            roc_auc = None

    return {
        "accuracy": acc,
        "precision_macro": float(prec_macro),
        "recall_macro": float(rec_macro),
        "f1_macro": float(f1_macro),
        "precision_weighted": float(prec_wt),
        "recall_weighted": float(rec_wt),
        "f1_weighted": float(f1_wt),
        "roc_auc_ovr_macro": roc_auc,
        "confusion_matrix": cm,
        "per_class_report": per_class,
    }


def compute_regression_metrics(
    y_true_sev: Sequence[float],
    y_pred_sev: Sequence[float],
    sev_mask: Sequence[bool],
) -> Dict[str, Any]:
    """Compute MAE and RMSE strictly on samples with ground-truth severity annotations."""
    mask_arr = np.asarray(sev_mask, dtype=bool)
    valid_count = int(mask_arr.sum())
    if valid_count == 0:
        return {
            "has_severity_gt": False,
            "valid_count": 0,
            "mae": None,
            "rmse": None,
        }

    yt = np.asarray(y_true_sev, dtype=np.float64)[mask_arr]
    yp = np.asarray(y_pred_sev, dtype=np.float64)[mask_arr]
    mae = float(mean_absolute_error(yt, yp))
    rmse = float(root_mean_squared_error(yt, yp))
    return {
        "has_severity_gt": True,
        "valid_count": valid_count,
        "mae": mae,
        "rmse": rmse,
    }


def score_to_severity_grade(
    score: float,
    thresholds: Optional[Dict[str, List[float]]],
) -> Optional[str]:
    """
    Convert continuous severity score into a discrete grade ONLY when valid dataset-defined
    thresholds are provided, e.g. {"Mild": [0.0, 2.0], "Moderate": [2.0, 5.0], "Severe": [5.0, 10.0]}.
    """
    if not thresholds:
        return None
    for grade_name, bounds in thresholds.items():
        if not isinstance(bounds, (list, tuple)) or len(bounds) != 2:
            continue
        low, high = float(bounds[0]), float(bounds[1])
        if low <= score <= high:
            return str(grade_name)
    return None
