# Test Evaluation Report

- **Checkpoint**: `outputs/comparison/spatial/training/best_model.pt` (epoch 4)
- **Unseen Test Samples**: 742
- **Disease Classes**: Emphysema, Fibrosis, Normal, Pneumonia

## Classification Metrics
- **Accuracy**: 0.7763
- **Macro Precision**: 0.8336
- **Macro Recall**: 0.6482
- **Macro F1-Score**: 0.6601
- **Weighted F1-Score**: 0.7467
- **Macro ROC-AUC (OvR)**: 0.9414

## Severity Regression Metrics
- **Status**: No ground-truth severity annotations present in dataset (`MAE: N/A`, `RMSE: N/A`).