import torch
import torch.nn as nn
from torchvision import models


def build_model(n_classes: int, pretrained: bool = True) -> nn.Module:
    weights = models.ResNet50_Weights.IMAGENET1K_V2 if pretrained else None
    m = models.resnet50(weights=weights)
    m.fc = nn.Sequential(nn.Dropout(0.3), nn.Linear(m.fc.in_features, n_classes))
    return m


def load_checkpoint(path: str, device: str = "cpu"):
    ck = torch.load(path, map_location=device)
    m = build_model(len(ck["classes"]), pretrained=False)
    m.load_state_dict(ck["state"])
    return m.to(device).eval(), ck["classes"]
