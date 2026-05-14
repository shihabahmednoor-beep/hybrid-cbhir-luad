"""
DataLoader Utilities
أدوات تحميل البيانات
"""

import os
import torch
from torch.utils.data import DataLoader, random_split, Dataset, Subset
from typing import Tuple, Optional
from PIL import Image

from .dataset import MedicalImageDataset, TripletDataset, KimiaPatch24CDataset
from .transforms import get_train_transforms, get_val_transforms


class TransformSubset(Dataset):
    """Subset wrapper that applies its own transform instead of the parent's."""

    def __init__(self, subset: Subset, transform):
        self.subset = subset
        self.transform = transform

    def __len__(self):
        return len(self.subset)

    def __getitem__(self, idx):
        # Get the original index in the full dataset
        real_idx = self.subset.indices[idx]
        img_path, label = self.subset.dataset.samples[real_idx]

        image = Image.open(img_path).convert('RGB')
        if self.transform:
            image = self.transform(image)

        return image, label


def create_dataloaders(
    train_dir: str,
    val_dir: Optional[str] = None,
    batch_size: int = 16,
    image_size: Tuple[int, int] = (224, 224),
    num_workers: int = 4,
    val_split: float = 0.2,
    pin_memory: bool = True,
    seed: int = 42
) -> Tuple[DataLoader, DataLoader, list, int]:
    """
    Create train and validation data loaders.

    Args:
        train_dir: Path to training data
        val_dir: Path to validation data (if separate)
        batch_size: Batch size
        image_size: Image size (H, W)
        num_workers: Number of data loading workers
        val_split: Validation split ratio (if val_dir not provided)
        pin_memory: Pin memory for faster GPU transfer
        seed: Random seed for split

    Returns:
        train_loader: Training data loader
        val_loader: Validation data loader
        classes: List of class names
        num_classes: Number of classes
    """
    # Windows: cap workers to avoid shared memory exhaustion (error 1455)
    if os.name == 'nt' and num_workers > 2:
        print(f"[WARN] Windows detected: reducing num_workers from {num_workers} to 2 to avoid shared memory issues")
        num_workers = 2

    # Transforms
    train_transform = get_train_transforms(image_size)
    val_transform = get_val_transforms(image_size)

    if val_dir is not None:
        # Separate validation directory
        train_dataset = MedicalImageDataset(train_dir, transform=train_transform)
        val_dataset = MedicalImageDataset(val_dir, transform=val_transform)
    else:
        # Split training data
        full_dataset = MedicalImageDataset(train_dir, transform=train_transform)

        val_size = int(len(full_dataset) * val_split)
        train_size = len(full_dataset) - val_size

        train_subset, val_subset = random_split(
            full_dataset,
            [train_size, val_size],
            generator=torch.Generator().manual_seed(seed)
        )

        # Train subset keeps augmentation, Val subset uses clean transform
        train_dataset = train_subset
        val_dataset = TransformSubset(val_subset, val_transform)

    # Get classes
    if val_dir is not None:
        classes = train_dataset.classes
    else:
        classes = full_dataset.classes

    num_classes = len(classes)

    # Create data loaders
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=pin_memory and torch.cuda.is_available(),
        drop_last=True,
        persistent_workers=num_workers > 0
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=pin_memory and torch.cuda.is_available(),
        persistent_workers=num_workers > 0
    )

    print(f"\nDataLoader Summary:")
    print(f"   Training samples: {len(train_dataset)}")
    print(f"   Validation samples: {len(val_dataset)}")
    print(f"   Classes: {classes}")
    print(f"   Batch size: {batch_size}")
    print(f"   Num workers: {num_workers}")

    return train_loader, val_loader, classes, num_classes


def create_triplet_dataloader(
    train_dir: str,
    batch_size: int = 16,
    image_size: Tuple[int, int] = (224, 224),
    num_workers: int = 4,
    num_triplets_per_anchor: int = 1,
    pin_memory: bool = True
) -> DataLoader:
    """
    Create triplet data loader for contrastive learning.

    Args:
        train_dir: Path to training data
        batch_size: Batch size
        image_size: Image size
        num_workers: Number of workers
        num_triplets_per_anchor: Triplets per anchor
        pin_memory: Pin memory

    Returns:
        Triplet data loader
    """
    transform = get_train_transforms(image_size)

    dataset = TripletDataset(
        train_dir,
        transform=transform,
        num_triplets_per_anchor=num_triplets_per_anchor
    )

    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=pin_memory and torch.cuda.is_available(),
        drop_last=True
    )

    return loader


def create_kimia_dataloaders(
    data_dir: str,
    batch_size: int = 16,
    image_size: Tuple[int, int] = (224, 224),
    num_workers: int = 2,
    pin_memory: bool = True
) -> Tuple[DataLoader, DataLoader, list, int]:
    """
    Create train and validation data loaders for Kimia Patch24C dataset.

    Args:
        data_dir: Path to 'Kimia Patch24C' root (contains train/ and validate/)
        batch_size: Batch size
        image_size: Image size (H, W)
        num_workers: Number of data loading workers
        pin_memory: Pin memory for faster GPU transfer

    Returns:
        train_loader, val_loader, classes, num_classes
    """
    # Windows: cap workers
    if os.name == 'nt' and num_workers > 2:
        num_workers = 2

    train_transform = get_train_transforms(image_size)
    val_transform = get_val_transforms(image_size)

    train_images_dir = os.path.join(data_dir, 'train', 'images')
    val_images_dir = os.path.join(data_dir, 'validate', 'images')

    train_dataset = KimiaPatch24CDataset(train_images_dir, transform=train_transform)
    val_dataset = KimiaPatch24CDataset(val_images_dir, transform=val_transform)

    classes = train_dataset.classes
    num_classes = len(classes)

    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=pin_memory and torch.cuda.is_available(),
        drop_last=True,
        persistent_workers=num_workers > 0
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=pin_memory and torch.cuda.is_available(),
        persistent_workers=num_workers > 0
    )

    print(f"\nKimia Patch24C DataLoader Summary:")
    print(f"   Training samples: {len(train_dataset)}")
    print(f"   Validation samples: {len(val_dataset)}")
    print(f"   Classes: {classes}")
    print(f"   Batch size: {batch_size}")

    return train_loader, val_loader, classes, num_classes
