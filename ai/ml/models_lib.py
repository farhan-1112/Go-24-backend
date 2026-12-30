"""Shared PyTorch model architectures & safe checkpoint helpers (BSD-3 / Apache-2.0 licensed backbones)."""

from typing import Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import models

SUPPORTED_MODELS = {
    "frozen_logreg": {
        "backbone": "mobilenet_v3_small",
        "license": "BSD-3-Clause (torchvision) + BSD-3-Clause (scikit-learn)",
    },
    "mobilenet_v3_small": {
        "backbone": "mobilenet_v3_small",
        "license": "BSD-3-Clause (torchvision)",
    },
    "mobilenet_v3_large": {
        "backbone": "mobilenet_v3_large",
        "license": "BSD-3-Clause (torchvision)",
    },
    "efficientnet_b0": {
        "backbone": "efficientnet_b0",
        "license": "Apache-2.0 / BSD-3-Clause (torchvision)",
    },
}


class CivicClassifierNet(nn.Module):
    """Wraps a torchvision backbone to emit both class logits and L2-normalized penultimate embeddings."""

    def __init__(self, arch: str = "mobilenet_v3_large", num_classes: int = 3, pretrained: bool = True):
        super().__init__()
        self.arch = arch
        self.num_classes = num_classes

        if arch in ("mobilenet_v3_small", "frozen_logreg"):
            weights = models.MobileNet_V3_Small_Weights.DEFAULT if pretrained else None
            base = models.mobilenet_v3_small(weights=weights)
            base.classifier[0].in_features
            self.features = base.features
            self.avgpool = base.avgpool
            self.embed_proj = nn.Sequential(
                base.classifier[0],
                base.classifier[1],
                base.classifier[2],
            )
            embed_dim = base.classifier[3].in_features
            self.head = nn.Linear(embed_dim, num_classes)
        elif arch == "mobilenet_v3_large":
            weights = models.MobileNet_V3_Large_Weights.DEFAULT if pretrained else None
            base = models.mobilenet_v3_large(weights=weights)
            self.features = base.features
            self.avgpool = base.avgpool
            self.embed_proj = nn.Sequential(
                base.classifier[0],
                base.classifier[1],
                base.classifier[2],
            )
            embed_dim = base.classifier[3].in_features
            self.head = nn.Linear(embed_dim, num_classes)
        elif arch == "efficientnet_b0":
            weights = models.EfficientNet_B0_Weights.DEFAULT if pretrained else None
            base = models.efficientnet_b0(weights=weights)
            embed_dim = base.classifier[1].in_features
            self.features = base.features
            self.avgpool = base.avgpool
            self.embed_proj = nn.Dropout(p=0.2, inplace=False)
            self.head = nn.Linear(embed_dim, num_classes)
        else:
            raise ValueError(f"Unsupported architecture '{arch}'")

        self.embed_dim = embed_dim

    def extract_embedding(self, x: torch.Tensor) -> torch.Tensor:
        feats = self.features(x)
        pooled = torch.flatten(self.avgpool(feats), 1)
        emb = self.embed_proj(pooled)
        return F.normalize(emb, p=2, dim=1)

    def forward_with_embedding(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        feats = self.features(x)
        pooled = torch.flatten(self.avgpool(feats), 1)
        raw_emb = self.embed_proj(pooled)
        logits = self.head(raw_emb)
        norm_emb = F.normalize(raw_emb, p=2, dim=1)
        return logits, norm_emb

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        logits, _ = self.forward_with_embedding(x)
        return logits
