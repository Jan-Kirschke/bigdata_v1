"""Phase 3: Interchangeable backbone, loss, sampler registries and training loop."""

from __future__ import annotations

from collections import Counter
from typing import Any, Callable

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, WeightedRandomSampler
from torchvision import models

from ..clean_split.manifest import CLASSES


def _build_resnet18(num_classes: int, pretrained: bool) -> nn.Module:
    weights = models.ResNet18_Weights.DEFAULT if pretrained else None
    model = models.resnet18(weights=weights)
    model.fc = nn.Linear(model.fc.in_features, num_classes)
    return model


def _build_efficientnet_b0(num_classes: int, pretrained: bool) -> nn.Module:
    weights = models.EfficientNet_B0_Weights.DEFAULT if pretrained else None
    model = models.efficientnet_b0(weights=weights)
    model.classifier[1] = nn.Linear(model.classifier[1].in_features, num_classes)
    return model


def _build_convnext_tiny(num_classes: int, pretrained: bool) -> nn.Module:
    weights = models.ConvNeXt_Tiny_Weights.DEFAULT if pretrained else None
    model = models.convnext_tiny(weights=weights)
    model.classifier[2] = nn.Linear(model.classifier[2].in_features, num_classes)
    return model


BACKBONES: dict[str, Callable[[int, bool], nn.Module]] = {
    "resnet18": _build_resnet18,
    "efficientnet_b0": _build_efficientnet_b0,
    "convnext_tiny": _build_convnext_tiny,
}


def build_backbone(name: str, num_classes: int = len(CLASSES), pretrained: bool = True) -> nn.Module:
    if name not in BACKBONES:
        raise ValueError(f"Unknown backbone '{name}'. Available: {sorted(BACKBONES)}")
    return BACKBONES[name](num_classes, pretrained)


def _ce_loss(train_labels: list[int], num_classes: int) -> nn.Module:
    return nn.CrossEntropyLoss()


def _weighted_ce_loss(train_labels: list[int], num_classes: int) -> nn.Module:
    counts = Counter(train_labels)
    total = len(train_labels)
    weights = torch.tensor(
        [total / (num_classes * max(1, counts.get(c, 0))) for c in range(num_classes)],
        dtype=torch.float32,
    )
    weights = weights / weights.mean()
    return nn.CrossEntropyLoss(weight=weights)


def _outerwear_boost_loss(train_labels: list[int], num_classes: int) -> nn.Module:
    counts = Counter(train_labels)
    total = len(train_labels)
    weights = [total / (num_classes * max(1, counts.get(c, 0))) for c in range(num_classes)]
    # Extra 1.5x penalty on outerwear classes (0,1,2) vs 'other' (3) to reduce false negatives
    for idx in range(num_classes - 1):
        weights[idx] *= 1.5
    t = torch.tensor(weights, dtype=torch.float32)
    t = t / t.mean()
    return nn.CrossEntropyLoss(weight=t)


LOSSES: dict[str, Callable[[list[int], int], nn.Module]] = {
    "ce": _ce_loss,
    "weighted_ce": _weighted_ce_loss,
    "outerwear_boost": _outerwear_boost_loss,
}


def build_loss(name: str, train_labels: list[int], num_classes: int = len(CLASSES)) -> nn.Module:
    if name not in LOSSES:
        raise ValueError(f"Unknown loss '{name}'. Available: {sorted(LOSSES)}")
    return LOSSES[name](train_labels, num_classes)


SAMPLERS = ("shuffle", "weighted")


def make_train_loader(
    dataset: Any,
    batch_size: int = 16,
    sampler_name: str = "shuffle",
    num_workers: int = 0,
) -> DataLoader:
    if sampler_name == "shuffle":
        return DataLoader(dataset, batch_size=batch_size, shuffle=True, num_workers=num_workers)
    if sampler_name == "weighted":
        labels = [dataset.class_to_idx[r["label"]] for r in dataset.rows]
        counts = Counter(labels)
        sample_weights = [1.0 / counts[y] for y in labels]
        sampler = WeightedRandomSampler(sample_weights, num_samples=len(labels), replacement=True)
        return DataLoader(dataset, batch_size=batch_size, sampler=sampler, num_workers=num_workers)
    raise ValueError(f"Unknown sampler '{sampler_name}'. Available: {SAMPLERS}")


@torch.no_grad()
def predict_loader(model: nn.Module, loader: DataLoader, device: torch.device) -> tuple[np.ndarray, np.ndarray, list[str]]:
    model.eval()
    all_probs: list[np.ndarray] = []
    all_labels: list[np.ndarray] = []
    all_paths: list[str] = []
    for x, y, paths in loader:
        logits = model(x.to(device))
        probs = torch.softmax(logits, dim=1).cpu().numpy()
        all_probs.append(probs)
        all_labels.append(y.numpy())
        all_paths.extend(paths)
    return np.vstack(all_probs), np.concatenate(all_labels), all_paths


def train_model(
    train_ds: Any,
    val_ds: Any,
    test_ds: Any,
    *,
    backbone: str = "resnet18",
    loss_name: str = "weighted_ce",
    sampler_name: str = "shuffle",
    pretrained: bool = True,
    freeze_backbone: bool = False,
    epochs: int = 5,
    batch_size: int = 16,
    lr: float = 3e-4,
    seed: int = 42,
) -> dict[str, Any]:
    torch.manual_seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = build_backbone(backbone, num_classes=len(CLASSES), pretrained=pretrained).to(device)

    if freeze_backbone:
        for name, param in model.named_parameters():
            if not (name.startswith("fc.") or name.startswith("classifier.")):
                param.requires_grad = False

    train_labels = [train_ds.class_to_idx[r["label"]] for r in train_ds.rows]
    criterion = build_loss(loss_name, train_labels, num_classes=len(CLASSES)).to(device)
    optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=lr, weight_decay=1e-4)

    train_loader = make_train_loader(train_ds, batch_size=batch_size, sampler_name=sampler_name)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False)
    test_loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False)

    history: list[dict[str, float]] = []
    best_val_loss = float("inf")
    best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}

    for epoch in range(1, epochs + 1):
        model.train()
        running_loss = 0.0
        for x, y, _ in train_loader:
            optimizer.zero_grad()
            logits = model(x.to(device))
            loss = criterion(logits, y.to(device))
            loss.backward()
            optimizer.step()
            running_loss += float(loss.item()) * len(y)

        model.eval()
        val_loss = 0.0
        with torch.no_grad():
            for x, y, _ in val_loader:
                logits = model(x.to(device))
                val_loss += float(criterion(logits, y.to(device)).item()) * len(y)

        epoch_train_loss = running_loss / max(1, len(train_ds))
        epoch_val_loss = val_loss / max(1, len(val_ds))
        history.append({"epoch": epoch, "train_loss": round(epoch_train_loss, 4), "val_loss": round(epoch_val_loss, 4)})
        if epoch_val_loss < best_val_loss:
            best_val_loss = epoch_val_loss
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}

    model.load_state_dict(best_state)
    val_probs, val_labels, val_paths = predict_loader(model, val_loader, device)
    test_probs, test_labels, test_paths = predict_loader(model, test_loader, device)

    return {
        "history": history,
        "val": {"probs": val_probs, "labels": val_labels, "paths": val_paths},
        "test": {"probs": test_probs, "labels": test_labels, "paths": test_paths},
    }
