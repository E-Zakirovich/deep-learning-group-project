"""
configs.py
~~~~~~~~~~

Shared settings in one place, so every model is trained the same way and only
the values that really must differ are different.
"""

from dataclasses import dataclass
from pathlib import Path

# folders (nothing in them goes into git)
ROOT = Path(__file__).resolve().parent
DATASET_DIR = ROOT / "dataset"
WEIGHTS_DIR = ROOT / "weights"
LOGS_DIR = ROOT / "logs"

# the same for every model
SEED = 42
EPOCHS = 20
WEIGHT_DECAY = 1e-4
NUM_WORKERS = 4


@dataclass
class ModelConfig:
    image_size: int
    batch_size: int
    lr: float


# LeNet only works with 32x32 images.
# AlexNet has no BatchNorm, so a big learning rate makes its loss explode.
# ConvNeXt starts from ImageNet weights, and small steps avoid destroying them.
MODEL_CONFIGS = {
    "lenet": ModelConfig(image_size=32, batch_size=64, lr=1e-3),
    "alexnet": ModelConfig(image_size=224, batch_size=32, lr=1e-4),
    "googlenet": ModelConfig(image_size=224, batch_size=32, lr=3e-4),
    "resnet": ModelConfig(image_size=224, batch_size=32, lr=3e-4),
    "convnext": ModelConfig(image_size=224, batch_size=32, lr=1e-4),
}
