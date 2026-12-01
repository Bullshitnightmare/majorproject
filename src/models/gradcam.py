"""Grad-CAM explainability utility without modifying the core model methodology."""

from typing import Optional
import cv2
import numpy as np
import torch
import torch.nn.functional as F

from src.models.densenet_dual_attention import DenseNet121DualAttention


class GradCAMExplainer:
    """
    Computes Grad-CAM over the post-attention spatial feature map (`model.attention`)
    for either the predicted/target disease class or the severity regression head.
    """

    def __init__(self, model: DenseNet121DualAttention) -> None:
        self.model = model

    def generate(
        self,
        input_tensor: torch.Tensor,
        base_rgb_uint8: np.ndarray,
        target_head: str = "classification",
        target_class: Optional[int] = None,
    ) -> np.ndarray:
        """
        Compute Grad-CAM heatmap overlay [H, W, 3] uint8 over base_rgb_uint8.

        input_tensor: [1, 3, H, W]
        """
        was_training = self.model.training
        self.model.eval()

        activations: Optional[torch.Tensor] = None
        gradients: Optional[torch.Tensor] = None

        def fwd_hook(_module, _inp, output):
            nonlocal activations
            # DualAttentionModule returns (attn_feat_map, attn_maps_dict)
            feat = output[0] if isinstance(output, tuple) else output
            activations = feat

            def bwd_hook(grad):
                nonlocal gradients
                gradients = grad

            feat.register_hook(bwd_hook)

        handle = self.model.attention.register_forward_hook(fwd_hook)
        try:
            self.model.zero_grad(set_to_none=True)
            out = self.model(input_tensor)

            if target_head == "severity":
                score = out["severity"][0]
            else:
                cls_idx = int(torch.argmax(out["logits"], dim=-1).item()) if target_class is None else int(target_class)
                score = out["logits"][0, cls_idx]

            score.backward()

            if activations is None or gradients is None:
                raise RuntimeError("Failed to capture Grad-CAM activations/gradients.")

            weights = torch.mean(gradients, dim=(2, 3), keepdim=True)  # [1, C, 1, 1]
            cam = torch.sum(weights * activations, dim=1, keepdim=True)  # [1, 1, h, w]
            cam = F.relu(cam)

            cam_np = cam.squeeze().detach().cpu().numpy()
            cam_min, cam_max = float(cam_np.min()), float(cam_np.max())
            if cam_max - cam_min > 1e-8:
                cam_np = (cam_np - cam_min) / (cam_max - cam_min)
            else:
                cam_np = np.zeros_like(cam_np)

            h, w = base_rgb_uint8.shape[:2]
            cam_resized = cv2.resize(cam_np, (w, h), interpolation=cv2.INTER_CUBIC)
            heatmap = cv2.applyColorMap(np.uint8(255 * cam_resized), cv2.COLORMAP_JET)
            heatmap_rgb = cv2.cvtColor(heatmap, cv2.COLOR_BGR2RGB)
            overlay = cv2.addWeighted(base_rgb_uint8, 0.58, heatmap_rgb, 0.42, 0)
            return overlay
        finally:
            handle.remove()
            self.model.zero_grad(set_to_none=True)
            if was_training:
                self.model.train()
