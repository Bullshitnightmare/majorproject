# Test Evaluation Report

- **Checkpoint**: `outputs/comparison/none/training/best_model.pt` (epoch 19)
- **Unseen Test Samples**: 742
- **Disease Classes**: Emphysema, Fibrosis, Normal, Pneumonia

## Classification Metrics
- **Accuracy**: 0.7412
- **Macro Precision**: 0.5497
- **Macro Recall**: 0.5946
- **Macro F1-Score**: 0.5698
- **Weighted F1-Score**: 0.6981
- **Macro ROC-AUC (OvR)**: 0.9180

## Severity Regression Metrics
- **Status**: No ground-truth severity annotations present in dataset (`MAE: N/A`, `RMSE: N/A`).