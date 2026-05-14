"""
Path Configuration
إعدادات المسارات
"""

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional


@dataclass
class PathConfig:
    """Path Configuration for the project"""

    # Base directories
    project_root: str = field(default_factory=lambda: str(Path(__file__).parent.parent))
    data_root: str = ""
    output_root: str = ""

    # Data paths
    train_dir: str = ""
    val_dir: str = ""
    test_dir: str = ""

    # Output paths
    checkpoint_dir: str = ""
    log_dir: str = ""
    figure_dir: str = ""
    export_dir: str = ""

    def __post_init__(self):
        # Set default paths if not provided
        if not self.data_root:
            self.data_root = os.path.join(self.project_root, "data")

        if not self.output_root:
            self.output_root = os.path.join(self.project_root, "outputs")

        if not self.train_dir:
            self.train_dir = os.path.join(self.data_root, "train")

        if not self.val_dir:
            self.val_dir = os.path.join(self.data_root, "val")

        if not self.test_dir:
            self.test_dir = os.path.join(self.data_root, "test")

        if not self.checkpoint_dir:
            self.checkpoint_dir = os.path.join(self.output_root, "checkpoints")

        if not self.log_dir:
            self.log_dir = os.path.join(self.output_root, "logs")

        if not self.figure_dir:
            self.figure_dir = os.path.join(self.output_root, "figures")

        if not self.export_dir:
            self.export_dir = os.path.join(self.output_root, "exports")

    def create_directories(self):
        """Create all required directories"""
        directories = [
            self.output_root,
            self.checkpoint_dir,
            self.log_dir,
            self.figure_dir,
            self.export_dir
        ]

        for directory in directories:
            os.makedirs(directory, exist_ok=True)
            print(f"[OK] Created: {directory}")

    def validate(self) -> bool:
        """Validate that required directories exist"""
        required = [self.train_dir]
        missing = [d for d in required if not os.path.exists(d)]

        if missing:
            print(f"[ERROR] Missing directories: {missing}")
            return False

        print("[OK] All required directories exist")
        return True

    def get_checkpoint_path(self, name: str) -> str:
        """Get full path for a checkpoint file"""
        return os.path.join(self.checkpoint_dir, f"{name}.pth")

    def get_log_path(self, name: str) -> str:
        """Get full path for a log file"""
        return os.path.join(self.log_dir, f"{name}.log")

    def get_figure_path(self, name: str, ext: str = "png") -> str:
        """Get full path for a figure file"""
        return os.path.join(self.figure_dir, f"{name}.{ext}")

    def __str__(self) -> str:
        return f"""
PathConfig:
  Project Root: {self.project_root}
  Data Root: {self.data_root}
  Output Root: {self.output_root}
  Train Dir: {self.train_dir}
  Val Dir: {self.val_dir}
  Checkpoint Dir: {self.checkpoint_dir}
  Log Dir: {self.log_dir}
"""


def get_default_paths(
    train_dir: Optional[str] = None,
    output_dir: Optional[str] = None
) -> PathConfig:
    """Get default path configuration"""
    config = PathConfig()

    if train_dir:
        config.train_dir = train_dir

    if output_dir:
        config.output_root = output_dir
        config.checkpoint_dir = os.path.join(output_dir, "checkpoints")
        config.log_dir = os.path.join(output_dir, "logs")
        config.figure_dir = os.path.join(output_dir, "figures")
        config.export_dir = os.path.join(output_dir, "exports")

    return config
