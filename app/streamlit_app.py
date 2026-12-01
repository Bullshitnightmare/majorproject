"""Module 10: Streamlit Clinical & Evaluation Application."""

import json
from pathlib import Path
import sys
import tempfile

import numpy as np
import pandas as pd
import streamlit as st
import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import load_config
from src.data.io import load_medical_image
from src.models.densenet_dual_attention import DenseNet121DualAttention
from src.models.gradcam import GradCAMExplainer
from src.preprocessing.pipeline import ChestXrayPreprocessor, PreprocessingConfig
from src.training.metrics import score_to_severity_grade


st.set_page_config(
    page_title="Chronic Lung Disease & Severity AI",
    page_icon="🫁",
    layout="wide",
)

CFG = load_config(PROJECT_ROOT / "configs" / "default.yaml")
OUTPUTS_DIR = PROJECT_ROOT / CFG["data"]["outputs_dir"]


@st.cache_resource
def load_trained_model(checkpoint_path: str):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt = torch.load(checkpoint_path, map_location=device, weights_only=False)
    model_cfg = ckpt["model_config"]
    class_names = ckpt["class_names"]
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
    return model, ckpt, device


def render_home_page() -> None:
    st.title("Multihead Attention Model for Chronic Lung Disease Classification and Severity Grading")
    st.markdown(
        """
        ### Proposed Methodology Pipeline
        ```
        INPUT DATA (DICOM / PNG / JPG)
          -> IMAGE PREPROCESSING (224x224 Resize, Denoising, CLAHE, Normalization)
          -> DENSENET121 BACKBONE (Pretrained Shared Feature Maps)
          -> SPATIAL & CHANNEL ATTENTION + FUSION
          -> DUAL PREDICTION HEADS (Disease Classification + Severity Regression)
          -> TRAINING & VALIDATION -> OPTUNA HPA -> TESTING -> FINAL OUTPUTS
        ```
        """
    )

    audit_path = OUTPUTS_DIR / "dataset_audit.json"
    if audit_path.exists():
        audit = json.loads(audit_path.read_text(encoding="utf-8"))
        st.subheader("Dataset Audit Summary")
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Included Images", audit["total_included_images"])
        c2.metric("Unique Patients", audit["unique_patients_included"])
        c3.metric("Disease Classes", len(audit["classes"]))
        c4.metric(
            "Patient Split Leakage",
            sum(audit["patient_leakage_overlap"].values()),
        )

        st.write("**Class Distribution Across Patient-Grouped Splits:**")
        split_df = pd.DataFrame(audit["split_class_distribution"]).T
        st.dataframe(split_df, use_container_width=True)

        if audit["cross_class_duplicate_groups"] > 0:
            st.info(
                f"Quarantined {audit['cross_class_duplicate_images']} conflicting cross-class duplicate images "
                f"({audit['cross_class_duplicate_groups']} MD5 groups) to preserve label integrity."
            )
        if audit["severity_annotations_present"] == 0:
            st.warning(
                "Dataset currently has 0 ground-truth severity annotations. "
                "Masked severity loss allows full disease classification training without fabricating severity labels."
            )
    else:
        st.info("Dataset audit has not been run yet. Run `python scripts/run_pipeline.py audit` first.")


def render_predict_page() -> None:
    st.title("Chest X-Ray Upload, Preprocessing Preview & Prediction")
    uploaded = st.file_uploader(
        "Upload a Chest X-Ray (DICOM `.dcm`, `.png`, `.jpg`, `.jpeg`)",
        type=["dcm", "dicom", "png", "jpg", "jpeg"],
    )

    col_opt1, col_opt2, col_opt3 = st.columns(3)
    denoiser = col_opt1.selectbox("Denoising Filter", ["bilateral", "nlm", "gaussian", "median", "none"], index=0)
    enhancement = col_opt2.selectbox("Enhancement", ["clahe", "hist_eq", "none"], index=0)
    gradcam_head = col_opt3.selectbox("Grad-CAM Target Head", ["classification", "severity"], index=0)

    if uploaded is None:
        st.info("Upload a chest X-ray image above to preview preprocessing and run inference.")
        return

    suffix = Path(uploaded.name).suffix or ".png"
    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
        tmp.write(uploaded.read())
        tmp_path = Path(tmp.name)

    try:
        rgb, meta = load_medical_image(tmp_path)
    finally:
        tmp_path.unlink(missing_ok=True)

    prep_cfg = PreprocessingConfig(
        image_size=int(CFG["preprocessing"]["image_size"]),
        denoiser=denoiser,
        enhancement=enhancement,
        clahe_clip_limit=float(CFG["preprocessing"]["clahe_clip_limit"]),
        clahe_tile_grid=tuple(CFG["preprocessing"]["clahe_tile_grid"]),
    )
    preprocessor = ChestXrayPreprocessor(prep_cfg)
    stages = preprocessor.process_stages(rgb)

    st.subheader("Image Preprocessing Preview")
    p1, p2, p3 = st.columns(3)
    p1.image(stages["resized_rgb"], caption=f"Original ({meta['orig_width']}x{meta['orig_height']} -> 224x224)", use_container_width=True)
    p2.image(stages["denoised"], caption=f"Denoised ({denoiser})", use_container_width=True)
    p3.image(stages["enhanced"], caption=f"Enhanced ({enhancement.upper()})", use_container_width=True)

    ckpt_path = OUTPUTS_DIR / "training" / "best_model.pt"
    if not ckpt_path.exists():
        st.warning(
            f"No trained model checkpoint found at `{ckpt_path}`. "
            "Train the model on Colab GPU first, then place `best_model.pt` in `outputs/training/`."
        )
        return

    model, ckpt, device = load_trained_model(str(ckpt_path))
    class_names = ckpt["class_names"]
    thresholds = ckpt.get("severity_thresholds") or CFG["data"].get("severity_thresholds")
    audit_path = OUTPUTS_DIR / "dataset_audit.json"
    has_sev_gt = False
    if audit_path.exists():
        has_sev_gt = json.loads(audit_path.read_text(encoding="utf-8")).get("severity_annotations_present", 0) > 0

    norm_img = preprocessor.to_normalized_float(stages["final_rgb"])
    tensor = torch.from_numpy(np.transpose(norm_img, (2, 0, 1)).copy()).unsqueeze(0).to(device)

    with torch.no_grad():
        out = model(tensor)
        probs = out["probs"][0].detach().cpu().numpy()
        sev_score = float(out["severity"][0].detach().cpu().item())

    pred_idx = int(np.argmax(probs))
    pred_class = class_names[pred_idx]
    confidence = float(probs[pred_idx])
    sev_grade = score_to_severity_grade(sev_score, thresholds)

    explainer = GradCAMExplainer(model)
    gradcam_overlay = explainer.generate(
        tensor, stages["final_rgb"], target_head=gradcam_head, target_class=pred_idx
    )

    st.subheader("Prediction & Explainability Results")
    r1, r2, r3 = st.columns(3)
    r1.metric("Predicted Disease", pred_class)
    r2.metric("Confidence", f"{confidence * 100:.2f}%")
    if has_sev_gt:
        r3.metric("Predicted Severity Score", f"{sev_score:.3f}", delta=sev_grade or "No threshold grade")
    else:
        r3.metric("Predicted Severity Score (Uncalibrated)", f"{sev_score:.3f}")

    if not has_sev_gt:
        st.info(
            "Severity Grade is not assigned because the current training dataset contains no ground-truth "
            "severity annotations or dataset-defined severity thresholds."
        )
    elif sev_grade is not None:
        st.success(f"Dataset-Threshold Severity Grade: **{sev_grade}**")

    g1, g2 = st.columns(2)
    prob_df = pd.DataFrame({"Disease": class_names, "Probability": probs}).set_index("Disease")
    g1.subheader("Class Probabilities")
    g1.bar_chart(prob_df)

    g2.subheader(f"Grad-CAM Explainability ({gradcam_head.title()} Head)")
    g2.image(gradcam_overlay, caption="Grad-CAM Attention Overlay", use_container_width=True)


def render_performance_page() -> None:
    st.title("Model Performance, Optimization & Comparison")

    tab1, tab2, tab3, tab4 = st.tabs([
        "Training & Validation",
        "Test Evaluation",
        "Optuna HPA",
        "Model Comparison",
    ])

    with tab1:
        loss_img = OUTPUTS_DIR / "training" / "loss_curves.png"
        metric_img = OUTPUTS_DIR / "training" / "metric_curves.png"
        summary_path = OUTPUTS_DIR / "training" / "training_summary.json"
        if summary_path.exists():
            summary = json.loads(summary_path.read_text(encoding="utf-8"))
            st.json(summary)
        if loss_img.exists():
            st.image(str(loss_img), caption="Training vs Validation Loss Curves", use_container_width=True)
        if metric_img.exists():
            st.image(str(metric_img), caption="Training vs Validation Accuracy & MAE Curves", use_container_width=True)
        if not summary_path.exists():
            st.info("Training curves not available yet. Run training on Colab GPU first.")

    with tab2:
        eval_json = OUTPUTS_DIR / "evaluation" / "evaluation_report.json"
        cm_img = OUTPUTS_DIR / "evaluation" / "confusion_matrix.png"
        roc_img = OUTPUTS_DIR / "evaluation" / "roc_curves.png"
        sev_img = OUTPUTS_DIR / "evaluation" / "severity_regression_plots.png"
        if eval_json.exists():
            rep = json.loads(eval_json.read_text(encoding="utf-8"))
            m = rep["metrics"]
            c1, c2, c3, c4 = st.columns(4)
            c1.metric("Test Accuracy", f"{m['accuracy']:.4f}")
            c2.metric("Macro F1", f"{m['f1_macro']:.4f}")
            c3.metric("Test MAE", f"{m['mae']:.4f}" if m["mae"] is not None else "N/A")
            c4.metric("Test RMSE", f"{m['rmse']:.4f}" if m["rmse"] is not None else "N/A")
            if cm_img.exists():
                st.image(str(cm_img), caption="Test Confusion Matrix", use_container_width=True)
            if roc_img.exists():
                st.image(str(roc_img), caption="Test ROC Curves", use_container_width=True)
            if sev_img.exists():
                st.image(str(sev_img), caption="Severity Regression Evaluation", use_container_width=True)
        else:
            st.info("Test evaluation report not available yet. Run `test` after training.")

    with tab3:
        hpa_json = OUTPUTS_DIR / "hpa" / "best_hparams.json"
        hpa_img = OUTPUTS_DIR / "hpa" / "hpa_optimization_history.png"
        trials_csv = OUTPUTS_DIR / "hpa" / "optuna_trials.csv"
        if hpa_json.exists():
            st.subheader("Best Optuna Hyperparameters (Validation Objective)")
            st.json(json.loads(hpa_json.read_text(encoding="utf-8")))
            if hpa_img.exists():
                st.image(str(hpa_img), use_container_width=True)
            if trials_csv.exists():
                st.dataframe(pd.read_csv(trials_csv), use_container_width=True)
        else:
            st.info("Optuna HPA results not available yet. Run `hpa` on Colab GPU first.")

    with tab4:
        comp_csv = OUTPUTS_DIR / "comparison" / "model_comparison.csv"
        comp_img = OUTPUTS_DIR / "comparison" / "model_comparison.png"
        if comp_csv.exists():
            st.dataframe(pd.read_csv(comp_csv), use_container_width=True)
            if comp_img.exists():
                st.image(str(comp_img), use_container_width=True)
        else:
            st.info("Model comparison results not available yet. Run `compare` on Colab GPU first.")


page = st.sidebar.radio("Navigation", ["Home", "Predict & Explain", "Model Performance"])
if page == "Home":
    render_home_page()
elif page == "Predict & Explain":
    render_predict_page()
else:
    render_performance_page()
