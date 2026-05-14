"""
Dataset Classes
فئات البيانات
"""

import os
import torch
from torch.utils.data import Dataset
from PIL import Image
from typing import List, Tuple, Optional, Callable, Dict
import random


class MedicalImageDataset(Dataset):
    """
    Medical Image Dataset

    Loads images organized in class folders:
        root_dir/
        ├── class_1/
        │   ├── img1.png
        │   └── img2.png
        ├── class_2/
        │   └── ...
    """

    VALID_EXTENSIONS = {'.png', '.jpg', '.jpeg', '.bmp', '.tif', '.tiff'}

    def __init__(
        self,
        root_dir: str,
        transform: Optional[Callable] = None,
        return_path: bool = False
    ):
        """
        Args:
            root_dir: Path to dataset root directory
            transform: Optional transform to apply to images
            return_path: Whether to return image path with sample
        """
        self.root_dir = root_dir
        self.transform = transform
        self.return_path = return_path

        self.samples: List[Tuple[str, int]] = []
        self.classes: List[str] = []
        self.class_to_idx: Dict[str, int] = {}

        self._scan_directory()

    def _scan_directory(self):
        """Scan directory for images."""
        if not os.path.exists(self.root_dir):
            raise ValueError(f"Dataset directory not found: {self.root_dir}")

        # Find all class directories (skip __pycache__, hidden dirs, etc.)
        SKIP_DIRS = {'__pycache__', '.git', '.ipynb_checkpoints', '__MACOSX', '.DS_Store'}
        for class_name in sorted(os.listdir(self.root_dir)):
            class_path = os.path.join(self.root_dir, class_name)

            if not os.path.isdir(class_path):
                continue

            # Skip system/hidden directories
            if class_name.startswith('.') or class_name.startswith('__') or class_name in SKIP_DIRS:
                continue

            # Register class
            self.classes.append(class_name)
            class_idx = len(self.classes) - 1
            self.class_to_idx[class_name] = class_idx

            # Find images in class folder
            for img_name in os.listdir(class_path):
                ext = os.path.splitext(img_name)[1].lower()

                if ext in self.VALID_EXTENSIONS:
                    img_path = os.path.join(class_path, img_name)
                    self.samples.append((img_path, class_idx))

        print(f"[OK] Loaded {len(self.samples)} images from {len(self.classes)} classes")
        for cls_name, cls_idx in self.class_to_idx.items():
            count = sum(1 for _, idx in self.samples if idx == cls_idx)
            print(f"   - {cls_name}: {count} images")

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int):
        img_path, label = self.samples[idx]

        # Load image
        image = Image.open(img_path).convert('RGB')

        # Apply transform
        if self.transform:
            image = self.transform(image)

        if self.return_path:
            return image, label, img_path
        return image, label

    def get_class_weights(self) -> torch.Tensor:
        """Compute class weights for imbalanced datasets."""
        class_counts = torch.zeros(len(self.classes))

        for _, label in self.samples:
            class_counts[label] += 1

        weights = 1.0 / class_counts
        weights = weights / weights.sum() * len(self.classes)

        return weights


class KimiaPatch24CDataset(Dataset):
    """
    Kimia Patch24C Dataset

    Loads images where class label is encoded in filename prefix:
        images_dir/
        ├── 1-0.png      → class 0
        ├── 1-100.png     → class 0
        ├── 2-0.png       → class 1
        ├── 3-0.png       → class 2
    """

    VALID_EXTENSIONS = {'.png', '.jpg', '.jpeg', '.bmp', '.tif', '.tiff'}
    CLASS_NAMES = ['class_1', 'class_2', 'class_3']

    def __init__(
        self,
        images_dir: str,
        transform: Optional[Callable] = None,
        return_path: bool = False
    ):
        self.images_dir = images_dir
        self.transform = transform
        self.return_path = return_path

        self.samples: List[Tuple[str, int]] = []
        self.classes: List[str] = []
        self.class_to_idx: Dict[str, int] = {}

        self._scan_directory()

    def _scan_directory(self):
        """Scan directory and extract class from filename prefix."""
        if not os.path.exists(self.images_dir):
            raise ValueError(f"Images directory not found: {self.images_dir}")

        # Discover classes from filename prefixes
        class_prefixes = set()
        for fname in os.listdir(self.images_dir):
            ext = os.path.splitext(fname)[1].lower()
            if ext in self.VALID_EXTENSIONS and '-' in fname:
                prefix = fname.split('-')[0]
                class_prefixes.add(prefix)

        # Sort prefixes and assign indices
        for idx, prefix in enumerate(sorted(class_prefixes)):
            class_name = f'class_{prefix}'
            self.classes.append(class_name)
            self.class_to_idx[class_name] = idx

        # Load all samples
        prefix_to_idx = {prefix: idx for idx, prefix in enumerate(sorted(class_prefixes))}
        for fname in sorted(os.listdir(self.images_dir)):
            ext = os.path.splitext(fname)[1].lower()
            if ext in self.VALID_EXTENSIONS and '-' in fname:
                prefix = fname.split('-')[0]
                if prefix in prefix_to_idx:
                    img_path = os.path.join(self.images_dir, fname)
                    self.samples.append((img_path, prefix_to_idx[prefix]))

        print(f"[OK] Loaded {len(self.samples)} images from {len(self.classes)} classes (Kimia Patch24C)")
        for cls_name, cls_idx in self.class_to_idx.items():
            count = sum(1 for _, idx in self.samples if idx == cls_idx)
            print(f"   - {cls_name}: {count} images")

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int):
        img_path, label = self.samples[idx]
        image = Image.open(img_path).convert('RGB')

        if self.transform:
            image = self.transform(image)

        if self.return_path:
            return image, label, img_path
        return image, label

    def get_class_weights(self) -> torch.Tensor:
        """Compute class weights for imbalanced datasets."""
        class_counts = torch.zeros(len(self.classes))
        for _, label in self.samples:
            class_counts[label] += 1
        weights = 1.0 / class_counts
        weights = weights / weights.sum() * len(self.classes)
        return weights


class TripletDataset(Dataset):
    """
    Triplet Dataset for Contrastive Learning

    Returns (anchor, positive, negative) triplets.
    """

    def __init__(
        self,
        root_dir: str,
        transform: Optional[Callable] = None,
        num_triplets_per_anchor: int = 1
    ):
        """
        Args:
            root_dir: Path to dataset root
            transform: Transform to apply
            num_triplets_per_anchor: Number of triplets per anchor
        """
        self.base_dataset = MedicalImageDataset(root_dir, transform)
        self.transform = transform
        self.num_triplets_per_anchor = num_triplets_per_anchor

        # Group samples by class
        self.class_to_samples: Dict[int, List[int]] = {}
        for idx, (_, label) in enumerate(self.base_dataset.samples):
            if label not in self.class_to_samples:
                self.class_to_samples[label] = []
            self.class_to_samples[label].append(idx)

        self.num_classes = len(self.class_to_samples)

    def __len__(self) -> int:
        return len(self.base_dataset) * self.num_triplets_per_anchor

    def __getitem__(self, idx: int):
        anchor_idx = idx % len(self.base_dataset)
        anchor_path, anchor_label = self.base_dataset.samples[anchor_idx]

        # Load anchor
        anchor_img = Image.open(anchor_path).convert('RGB')
        if self.transform:
            anchor_img = self.transform(anchor_img)

        # Select positive (same class, different image)
        pos_candidates = [
            i for i in self.class_to_samples[anchor_label]
            if i != anchor_idx
        ]

        if pos_candidates:
            pos_idx = random.choice(pos_candidates)
        else:
            # Only one sample in class, use same sample
            pos_idx = anchor_idx

        pos_path, _ = self.base_dataset.samples[pos_idx]
        pos_img = Image.open(pos_path).convert('RGB')
        if self.transform:
            pos_img = self.transform(pos_img)

        # Select negative (different class)
        neg_classes = [c for c in self.class_to_samples.keys() if c != anchor_label]
        neg_class = random.choice(neg_classes)
        neg_idx = random.choice(self.class_to_samples[neg_class])

        neg_path, neg_label = self.base_dataset.samples[neg_idx]
        neg_img = Image.open(neg_path).convert('RGB')
        if self.transform:
            neg_img = self.transform(neg_img)

        return {
            'anchor': anchor_img,
            'positive': pos_img,
            'negative': neg_img,
            'anchor_label': anchor_label,
            'negative_label': neg_label
        }

    @property
    def classes(self):
        return self.base_dataset.classes

    @property
    def class_to_idx(self):
        return self.base_dataset.class_to_idx
