# Test Evaluation Report

- **Checkpoint**: `outputs/comparison/dual/training/best_model.pt` (epoch 3)
- **Unseen Test Samples**: 742
- **Disease Classes**: Emphysema, Fibrosis, Normal, Pneumonia

## Classification Metrics
- **Accuracy**: 0.7763
- **Macro Precision**: 0.7850
- **Macro Recall**: 0.7300
- **Macro F1-Score**: 0.7448
- **Weighted F1-Score**: 0.7751
- **Macro ROC-AUC (OvR)**: 0.9370

## Severity Regression Metrics
- **Status**: No ground-truth severity annotations present in dataset (`MAE: N/A`, `RMSE: N/A`).