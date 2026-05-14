"""
Data Transforms - OpenCV-based Augmentation
تحويلات البيانات - باستخدام OpenCV مع BORDER_REFLECT
"""

import cv2
import random
import numpy as np
import torch
from typing import Tuple, List
from torchvision import transforms
from PIL import Image


class ImageGenerator:
    """
    OpenCV-based image augmentation with BORDER_REFLECT.
    Avoids black border artifacts from rotation/affine transforms.
    """

    def __init__(
        self,
        image_size: Tuple[int, int] = (224, 224),
        rotation_range: float = 20.0,
        width_shift_range: float = 0.1,
        height_shift_range: float = 0.1,
        horizontal_flip: bool = True,
        vertical_flip: bool = True,
        zoom_range: Tuple[float, float] = (0.9, 1.1),
        brightness_range: Tuple[float, float] = (0.85, 1.15),
        contrast_range: Tuple[float, float] = (0.85, 1.15),
        saturation_range: Tuple[float, float] = (0.85, 1.15),
        erasing_prob: float = 0.15,
        erasing_scale: Tuple[float, float] = (0.02, 0.1),
    ):
        self.image_size = image_size
        self.rotation_range = rotation_range
        self.width_shift_range = width_shift_range
        self.height_shift_range = height_shift_range
        self.horizontal_flip = horizontal_flip
        self.vertical_flip = vertical_flip
        self.zoom_range = zoom_range
        self.brightness_range = brightness_range
        self.contrast_range = contrast_range
        self.saturation_range = saturation_range
        self.erasing_prob = erasing_prob
        self.erasing_scale = erasing_scale

    def __call__(self, image: Image.Image) -> torch.Tensor:
        """PIL Image → augmented torch.Tensor (C, H, W), normalized."""
        # PIL RGB → OpenCV BGR
        img = np.array(image)
        img = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)

        # Resize
        img = cv2.resize(img, (self.image_size[1], self.image_size[0]),
                         interpolation=cv2.INTER_LINEAR)

        # Apply augmentations in random order
        augmentations = [
            self._random_rotation,
            self._random_shift,
            self._random_flip,
            self._random_zoom,
            self._random_brightness,
            self._random_contrast,
            self._random_saturation,
        ]
        random.shuffle(augmentations)
        for augment in augmentations:
            img = augment(img)

        # BGR → RGB → Tensor → Normalize
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        img = np.ascontiguousarray(img)
        tensor = torch.from_numpy(img).clone().permute(2, 0, 1).float() / 255.0

        # ImageNet normalization
        tensor = transforms.functional.normalize(
            tensor,
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225]
        )

        # Random Erasing
        if random.random() < self.erasing_prob:
            tensor = self._random_erasing(tensor)

        return tensor

    def _random_rotation(self, image: np.ndarray) -> np.ndarray:
        if self.rotation_range > 0:
            angle = random.uniform(-self.rotation_range, self.rotation_range)
            h, w = image.shape[:2]
            center = (w // 2, h // 2)
            rotation_matrix = cv2.getRotationMatrix2D(center, angle, 1.0)
            image = cv2.warpAffine(image, rotation_matrix, (w, h),
                                   borderMode=cv2.BORDER_REFLECT)
        return image

    def _random_shift(self, image: np.ndarray) -> np.ndarray:
        h, w = image.shape[:2]
        tx = random.uniform(-self.width_shift_range, self.width_shift_range) * w if self.width_shift_range > 0 else 0
        ty = random.uniform(-self.height_shift_range, self.height_shift_range) * h if self.height_shift_range > 0 else 0
        if tx != 0 or ty != 0:
            shift_matrix = np.float32([[1, 0, tx], [0, 1, ty]])
            image = cv2.warpAffine(image, shift_matrix, (w, h),
                                   borderMode=cv2.BORDER_REFLECT)
        return image

    def _random_flip(self, image: np.ndarray) -> np.ndarray:
        if self.horizontal_flip and random.random() > 0.5:
            image = cv2.flip(image, 1)
        if self.vertical_flip and random.random() > 0.5:
            image = cv2.flip(image, 0)
        return image

    def _random_zoom(self, image: np.ndarray) -> np.ndarray:
        if self.zoom_range[0] != 1.0 or self.zoom_range[1] != 1.0:
            zoom_factor = random.uniform(self.zoom_range[0], self.zoom_range[1])
            h, w = image.shape[:2]
            new_h, new_w = int(h * zoom_factor), int(w * zoom_factor)
            zoomed = cv2.resize(image, (new_w, new_h), interpolation=cv2.INTER_LINEAR)
            if zoom_factor > 1.0:
                start_h = (new_h - h) // 2
                start_w = (new_w - w) // 2
                image = zoomed[start_h:start_h + h, start_w:start_w + w]
            else:
                pad_h = (h - new_h) // 2
                pad_w = (w - new_w) // 2
                image = cv2.copyMakeBorder(zoomed, pad_h, h - new_h - pad_h,
                                           pad_w, w - new_w - pad_w,
                                           cv2.BORDER_REFLECT)
        return image

    def _random_brightness(self, image: np.ndarray) -> np.ndarray:
        if self.brightness_range[0] != 1.0 or self.brightness_range[1] != 1.0:
            factor = random.uniform(self.brightness_range[0], self.brightness_range[1])
            hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV).astype(np.float32)
            hsv[..., 2] = np.clip(hsv[..., 2] * factor, 0, 255)
            image = cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2BGR)
        return image

    def _random_contrast(self, image: np.ndarray) -> np.ndarray:
        if self.contrast_range[0] != 1.0 or self.contrast_range[1] != 1.0:
            factor = np.float32(random.uniform(self.contrast_range[0], self.contrast_range[1]))
            img = image.astype(np.float32)
            mean_val = np.float32(img.mean())
            image = np.clip((img - mean_val) * factor + mean_val, 0, 255).astype(np.uint8)
        return image

    def _random_saturation(self, image: np.ndarray) -> np.ndarray:
        if self.saturation_range[0] != 1.0 or self.saturation_range[1] != 1.0:
            factor = random.uniform(self.saturation_range[0], self.saturation_range[1])
            hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV).astype(np.float32)
            hsv[..., 1] = np.clip(hsv[..., 1] * factor, 0, 255)
            image = cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2BGR)
        return image

    def _random_erasing(self, tensor: torch.Tensor) -> torch.Tensor:
        c, h, w = tensor.shape
        area = h * w
        erase_area = random.uniform(self.erasing_scale[0], self.erasing_scale[1]) * area
        aspect_ratio = random.uniform(0.3, 3.3)
        eh = int(np.sqrt(erase_area * aspect_ratio))
        ew = int(np.sqrt(erase_area / aspect_ratio))
        if eh < h and ew < w:
            top = random.randint(0, h - eh)
            left = random.randint(0, w - ew)
            # Use numpy random to avoid torch CUDA issues in DataLoader
            noise = torch.from_numpy(np.random.randn(c, eh, ew).astype(np.float32) * 0.2)
            tensor[:, top:top + eh, left:left + ew] = noise
        return tensor


def get_train_transforms(
    image_size: Tuple[int, int] = (224, 224),
    mean: List[float] = None,
    std: List[float] = None
) -> ImageGenerator:
    """
    Get training transforms using OpenCV-based augmentation.
    Uses BORDER_REFLECT to avoid black border artifacts.
    """
    return ImageGenerator(
        image_size=image_size,
        rotation_range=15.0,
        width_shift_range=0.1,
        height_shift_range=0.1,
        horizontal_flip=True,
        vertical_flip=True,
        zoom_range=(0.9, 1.1),
        brightness_range=(0.85, 1.15),
        contrast_range=(0.85, 1.15),
        saturation_range=(0.85, 1.15),
        erasing_prob=0.15,
        erasing_scale=(0.02, 0.1),
    )


def get_val_transforms(
    image_size: Tuple[int, int] = (224, 224),
    mean: List[float] = None,
    std: List[float] = None
) -> transforms.Compose:
    """
    Get validation/test transforms (no augmentation).
    """
    if mean is None:
        mean = [0.485, 0.456, 0.406]
    if std is None:
        std = [0.229, 0.224, 0.225]

    return transforms.Compose([
        transforms.Resize(image_size),
        transforms.ToTensor(),
        transforms.Normalize(mean=mean, std=std)
    ])


def get_inference_transforms(
    image_size: Tuple[int, int] = (224, 224),
    mean: List[float] = None,
    std: List[float] = None
) -> transforms.Compose:
    """Get inference transforms. Same as validation."""
    return get_val_transforms(image_size, mean, std)


class UnNormalize:
    """Reverse normalization for visualization."""

    def __init__(
        self,
        mean: List[float] = None,
        std: List[float] = None
    ):
        if mean is None:
            mean = [0.485, 0.456, 0.406]
        if std is None:
            std = [0.229, 0.224, 0.225]

        self.mean = mean
        self.std = std

    def __call__(self, tensor):
        for t, m, s in zip(tensor, self.mean, self.std):
            t.mul_(s).add_(m)
        return tensor
