# Multihead Attention Model for Chronic Lung Disease Classification and Severity Grading

End-to-end deep learning system implementing the proposed methodology:

```text
INPUT DATA (DICOM / PNG / JPG)
  -> IMAGE PREPROCESSING (224x224 Resize, Bilateral/NLM Denoising, CLAHE, ImageNet Normalization)
  -> DENSENET121 BACKBONE (Pretrained IMAGENET1K_V1 Feature Extractor)
  -> SPATIAL & CHANNEL ATTENTION + FEATURE FUSION
  -> DUAL PREDICTION HEADS (Disease Classification Head + Masked Severity Regression Head)
  -> TRAINING & VALIDATION -> OPTUNA HPA -> UNSEEN TESTING -> STREAMLIT APPLICATION + GRAD-CAM
```

## Project Structure

- `configs/default.yaml`: Pipeline, preprocessing, model, training, and Optuna HPA configuration.
- `src/data/`:
  - `io.py`: Unified loader for DICOM (`.dcm`, `.dicom` via `pydicom` with `MONOCHROME1` inversion and VOI LUT) and PNG/JPG/JPEG, plus patient ID extraction.
  - `audit.py`: Integrity check, MD5 duplicate & cross-class conflict quarantine, optional real severity CSV merging, and zero-leakage patient-grouped `train` / `val` / `test` splitting (`manifest.csv`).
  - `dataset.py`: Multi-task PyTorch `Dataset` and `DataLoader` factory.
- `src/preprocessing/pipeline.py`: 224x224 resizing, denoiser comparison (`none`, `gaussian`, `median`, `bilateral`, `nlm`), CLAHE enhancement, normalization, and visual comparison plotting.
- `src/models/`:
  - `attention.py`: Channel Attention, Spatial Attention, and `DualAttentionModule` (`parallel_residual`, `sequential`, `gated`, plus single-attention and vanilla ablation modes).
  - `densenet_dual_attention.py`: Pretrained `DenseNet121` backbone + Dual Attention + Classification & Severity Regression heads.
  - `losses.py`: Combined multi-task loss with **masked severity regression loss** (samples without severity labels contribute to classification without fabricating severity targets).
  - `gradcam.py`: Grad-CAM explainability over post-attention feature maps.
- `src/training/`:
  - `metrics.py`: Classification metrics (Accuracy, Precision, Recall, F1, Confusion Matrix, ROC-AUC), masked regression metrics (MAE, RMSE), and dataset-threshold severity grading.
  - `trainer.py`: Separate train/val loops, AMP GPU training, checkpoints (`best_model.pt`), early stopping, LR scheduling, and loss/metric graphs.
  - `hpa.py`: Optuna hyperparameter optimization strictly on validation metrics (`lr`, `batch_size`, `weight_decay`, `dropout`, `optimizer`, `cls_loss_weight`, `sev_loss_weight`).
  - `evaluate.py`: Unseen test evaluation, confusion matrix, ROC curves, regression plots, and JSON/Markdown reports.
  - `compare.py`: Controlled ablation comparison across Vanilla DenseNet121, Channel-only, Spatial-only, and Dual Attention.
- `scripts/run_pipeline.py`: CLI entrypoint for every stage.
- `notebooks/Colab_Train_HPA_Test.ipynb`: Google Colab GPU notebook for Optuna HPA, training, testing, and ablation comparison.
- `app/streamlit_app.py`: Interactive Streamlit clinical & evaluation dashboard.
- `tests/test_pipeline.py`: Automated verification suite.

## Quickstart Commands

### 1. Audit Dataset & Generate Leak-Free Patient Splits
```bash
python scripts/run_pipeline.py audit
```

### 2. Run Preprocessing & Denoiser Comparison
```bash
python scripts/run_pipeline.py preprocess
```

### 3. Run GPU Training, Optuna HPA, Testing & Comparison (Google Colab Free Tier — 2 Runs)
1. Upload `PROJECT.zip` (containing `data/`, `src/`, `configs/`, `scripts/`, `app/`, `requirements.txt`) to Google Drive (`MyDrive/PROJECT.zip`).
2. Open `notebooks/Colab_Train_HPA_Test.ipynb` in Google Colab with **Runtime -> Change runtime type -> T4 GPU**.
3. **Run 1 (~8–10 mins)**: Run the **Shared Setup Cell**, then **Cells 1A -> 1B -> 1C -> 1D** (`audit -> preprocess + 224x224 cache -> Optuna HPA -> train -> test -> gradcam`). Results automatically back up to `MyDrive/PROJECT_OUTPUTS/` and `MyDrive/outputs_colab.zip`.
4. **Run 2 (~5–6 mins)**: On your 2nd T4 GPU session, run the **Shared Setup Cell** (auto-restores Run 1 from Drive), then **Cells 2A -> 2B -> 2C** (auto-resume check + 4-way attention ablation `compare` + final `outputs_colab.zip`).
5. Download `outputs_colab.zip` and extract into `PROJECT/outputs/`.

Or run individual CLI stages directly on a CUDA machine:
```bash
# Hyperparameter Optimization (Validation only)
python scripts/run_pipeline.py hpa --n-trials 15

# Full Training & Validation with Best Hyperparameters
python scripts/run_pipeline.py train --use-best-hparams --epochs 30

# Unseen Test Set Evaluation
python scripts/run_pipeline.py test

# Attention Ablation Comparison
python scripts/run_pipeline.py compare --use-best-hparams --epochs 20
```

### 4. Launch the Web Application (Dark Clinical UI or Streamlit)
```bash
# Modern Dark Clinical UI (Recommended — matches LungDeepNet layout)
python app/web_server.py

# Or classic Streamlit dashboard
streamlit run app/streamlit_app.py
```

### 5. Run Automated Tests
```bash
pytest -v tests/
```

## Notes on Dataset Integrity & Severity Labels
- Original images inside `data/` are never modified.
- Conflicting cross-class exact MD5 duplicates are automatically quarantined (`excluded_reason="cross_class_duplicate"`).
- NIH patients appearing across multiple disease folders are grouped by `patient_id` so zero patient leakage occurs across `train`, `val`, and `test`.
- Ground-truth severity labels are never fabricated; when `data.severity_annotations_csv` is not provided, masked severity loss cleanly disables severity gradient updates while keeping the full dual-head architecture active and testable.
