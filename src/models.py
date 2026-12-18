"""Custom CNN (from scratch) + ResNet18 transfer-learning model.
Both models take the SAME input: (N,1,28,28) float in [0,1], white digit on black.
(The ResNet wrapper does the resize / 3-channel / ImageNet-normalisation INSIDE the model,
so both models can be dropped into exactly the same pipeline = fair comparison.)"""
from __future__ import annotations
import torch
import torch.nn as nn
import torch.nn.functional as F


class CustomCNN(nn.Module):
    """3 conv blocks (Conv-BN-ReLU x2 + MaxPool) -> FC. ~0.5 M parameters."""

    def __init__(self, num_classes: int = 10, dropout: float = 0.3):
        super().__init__()

        def block(i, o):
            return nn.Sequential(
                nn.Conv2d(i, o, 3, padding=1, bias=False), nn.BatchNorm2d(o), nn.ReLU(inplace=True),
                nn.Conv2d(o, o, 3, padding=1, bias=False), nn.BatchNorm2d(o), nn.ReLU(inplace=True),
                nn.MaxPool2d(2), nn.Dropout2d(0.1),
            )

        self.features = nn.Sequential(block(1, 32), block(32, 64), block(64, 128))   # 28->14->7->3
        self.classifier = nn.Sequential(
            nn.Flatten(), nn.Dropout(dropout),
            nn.Linear(128 * 3 * 3, 256), nn.BatchNorm1d(256), nn.ReLU(inplace=True),
            nn.Dropout(dropout), nn.Linear(256, num_classes),
        )
        self.register_buffer("mean", torch.tensor(0.13))
        self.register_buffer("std", torch.tensor(0.30))

    def forward(self, x):
        x = (x - self.mean) / self.std
        return self.classifier(self.features(x))


class ResNet18Transfer(nn.Module):
    """ImageNet-pretrained ResNet18, new 10-class head, full fine-tuning."""

    def __init__(self, num_classes: int = 10, input_size: int = 96, pretrained: bool = True):
        super().__init__()
        from torchvision import models
        weights = models.ResNet18_Weights.IMAGENET1K_V1 if pretrained else None
        self.net = models.resnet18(weights=weights)
        self.net.fc = nn.Sequential(nn.Dropout(0.2), nn.Linear(512, num_classes))
        self.input_size = input_size
        self.register_buffer("mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))

    def forward(self, x):
        x = F.interpolate(x, size=(self.input_size, self.input_size), mode="bilinear", align_corners=False)
        x = x.repeat(1, 3, 1, 1)
        x = (x - self.mean) / self.std
        return self.net(x)

    def head_params(self):
        return list(self.net.fc.parameters())

    def backbone_params(self):
        head = {id(p) for p in self.net.fc.parameters()}
        return [p for p in self.net.parameters() if id(p) not in head]

    def freeze_backbone(self, freeze: bool):
        for p in self.backbone_params():
            p.requires_grad = not freeze


MODEL_FILES = {"cnn": "custom_cnn_best.pt", "resnet18": "resnet18_best.pt"}
MODEL_TITLES = {"cnn": "Custom CNN", "resnet18": "ResNet18 (transfer)", "ensemble": "Ensemble (CNN+ResNet18)"}


def build_model(name: str, **kw) -> nn.Module:
    if name == "cnn":
        return CustomCNN()
    if name == "resnet18":
        return ResNet18Transfer(input_size=kw.get("input_size", 96), pretrained=kw.get("pretrained", True))
    raise ValueError(name)


def save_checkpoint(model, name, path, meta):
    torch.save({"name": name, "state_dict": model.state_dict(), "meta": meta}, path)


def load_model(path, device):
    ck = torch.load(path, map_location=device)
    name = ck["name"]
    meta = ck.get("meta", {})
    model = build_model(name, input_size=meta.get("input_size", 96), pretrained=False)
    model.load_state_dict(ck["state_dict"])
    return name, model.to(device).eval(), meta


@torch.no_grad()
def predict_probs(model, X_uint8, device, bs: int = 1024):
    """X_uint8: numpy (N,28,28) uint8  OR  float32 [0,1]. Returns numpy (N,10) probabilities."""
    import numpy as np
    model.eval()
    X = torch.as_tensor(X_uint8)
    X = X.float() / 255.0 if X.dtype == torch.uint8 else X.float()
    X = X.unsqueeze(1) if X.ndim == 3 else X
    out = []
    for i in range(0, len(X), bs):
        out.append(F.softmax(model(X[i:i + bs].to(device)), dim=1).cpu())
    return torch.cat(out).numpy() if out else np.zeros((0, 10), np.float32)
