# Test Evaluation Report

- **Checkpoint**: `outputs/comparison/channel/training/best_model.pt` (epoch 2)
- **Unseen Test Samples**: 742
- **Disease Classes**: Emphysema, Fibrosis, Normal, Pneumonia

## Classification Metrics
- **Accuracy**: 0.7884
- **Macro Precision**: 0.7471
- **Macro Recall**: 0.7820
- **Macro F1-Score**: 0.7530
- **Weighted F1-Score**: 0.7826
- **Macro ROC-AUC (OvR)**: 0.9482

## Severity Regression Metrics
- **Status**: No ground-truth severity annotations present in dataset (`MAE: N/A`, `RMSE: N/A`).