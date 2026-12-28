# model/multiscale_fusion.py
import torch
import torch.nn as nn


class MultiScaleFusion(nn.Module):
    """
    多尺度 + 结构级注意力融合
    """
    def __init__(self, hidden_dim=128, num_classes=3):
        super().__init__()

        # 时间尺度注意力
        self.scale_gate = nn.Sequential(
            nn.Linear(hidden_dim * 3, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 3)
        )

        self.classifier = nn.Linear(hidden_dim, num_classes)

    def forward(self, z_s, z_m, z_l):
        z_cat = torch.cat([z_s, z_m, z_l], dim=-1)

        alpha = torch.softmax(self.scale_gate(z_cat), dim=-1)

        z_fused = (
            alpha[:, 0:1] * z_s +
            alpha[:, 1:2] * z_m +
            alpha[:, 2:3] * z_l
        )

        logits = self.classifier(z_fused)
        return logits, alpha
