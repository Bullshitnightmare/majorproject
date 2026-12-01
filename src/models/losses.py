"""Module 5 & 6: Combined multi-task loss with masked severity regression."""

from typing import Dict, Optional, Tuple
import torch
import torch.nn as nn


class MultiTaskChestXrayLoss(nn.Module):
    """
    Combined multi-task loss:
      L_total = w_cls * L_cls + w_sev * L_sev_masked

    Samples lacking ground-truth severity labels (severity_mask == False) contribute
    full gradients to disease classification and zero gradient to severity regression.
    """

    def __init__(
        self,
        class_weights: Optional[torch.Tensor] = None,
        cls_loss_weight: float = 1.0,
        sev_loss_weight: float = 1.0,
        sev_loss_type: str = "smooth_l1",
    ) -> None:
        super().__init__()
        self.cls_loss_weight = float(cls_loss_weight)
        self.sev_loss_weight = float(sev_loss_weight)
        self.ce_loss = nn.CrossEntropyLoss(weight=class_weights)

        sev_loss_type = sev_loss_type.lower()
        if sev_loss_type == "smooth_l1":
            self.sev_criterion = nn.SmoothL1Loss(reduction="none")
        elif sev_loss_type == "mse":
            self.sev_criterion = nn.MSELoss(reduction="none")
        else:
            raise ValueError(f"Unsupported sev_loss_type: {sev_loss_type}")

    def forward(
        self,
        logits: torch.Tensor,
        pred_severity: torch.Tensor,
        target_labels: torch.Tensor,
        target_severity: torch.Tensor,
        severity_mask: torch.Tensor,
    ) -> Tuple[torch.Tensor, Dict[str, float]]:
        loss_cls = self.ce_loss(logits, target_labels)

        valid_mask = severity_mask.bool()
        valid_count = int(valid_mask.sum().item())
        if valid_count > 0:
            raw_sev = self.sev_criterion(pred_severity.view(-1), target_severity.view(-1))
            loss_sev = (raw_sev * valid_mask.float()).sum() / float(valid_count)
        else:
            # Keep graph connected cleanly with zero contribution when no severity GT exists
            loss_sev = pred_severity.sum() * 0.0

        total = self.cls_loss_weight * loss_cls + self.sev_loss_weight * loss_sev
        stats = {
            "total": float(total.detach().item()),
            "cls": float(loss_cls.detach().item()),
            "sev": float(loss_sev.detach().item()),
            "sev_valid_count": valid_count,
        }
        return total, stats
