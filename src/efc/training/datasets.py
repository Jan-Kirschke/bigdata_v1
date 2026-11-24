"""Phase 3: RGB-safe dataset and augmentation presets."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Callable

import torch
from PIL import Image
from torch.utils.data import Dataset
from torchvision import transforms

from ..clean_split.manifest import CLASSES

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def load_rgb_image(path: Path) -> Image.Image:
    """Loads an image and normalizes CMYK/Grayscale/RGBA to 3-channel RGB."""
    with Image.open(path) as im:
        return im.convert("RGB")


def build_transforms(preset: str = "minimal", img_size: int = 224) -> tuple[Callable, Callable]:
    """Returns (train_transform, eval_transform) for the selected augmentation preset."""
    eval_tf = transforms.Compose(
        [
            transforms.Resize((img_size, img_size)),
            transforms.ToTensor(),
            transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
        ]
    )
    if preset == "none":
        return eval_tf, eval_tf
    if preset == "minimal":
        train_tf = transforms.Compose(
            [
                transforms.Resize((img_size, img_size)),
                transforms.RandomHorizontalFlip(p=0.5),
                transforms.ToTensor(),
                transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
            ]
        )
        return train_tf, eval_tf
    if preset == "color_robust":
        train_tf = transforms.Compose(
            [
                transforms.RandomResizedCrop(img_size, scale=(0.8, 1.0)),
                transforms.RandomHorizontalFlip(p=0.5),
                transforms.ColorJitter(brightness=0.25, contrast=0.25, saturation=0.25, hue=0.05),
                transforms.ToTensor(),
                transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
            ]
        )
        return train_tf, eval_tf
    raise ValueError(f"Unknown augmentation preset '{preset}'. Available: ['color_robust', 'minimal', 'none']")


AUGMENTATIONS = ("none", "minimal", "color_robust")


class ManifestImageDataset(Dataset):
    """PyTorch Dataset backed by filtered Phase 2 manifest rows."""

    def __init__(
        self,
        dataset_dir: Path,
        rows: list[dict[str, Any]],
        transform: Callable | None = None,
        classes: tuple[str, ...] = CLASSES,
    ) -> None:
        self.dataset_dir = dataset_dir
        self.rows = rows
        self.transform = transform
        self.class_to_idx = {c: i for i, c in enumerate(classes)}

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, int, str]:
        row = self.rows[idx]
        img = load_rgb_image(self.dataset_dir / row["rel_path"])
        tensor = self.transform(img) if self.transform else transforms.ToTensor()(img)
        return tensor, self.class_to_idx[row["label"]], row["rel_path"]
