"""
dataset.py
~~~~~~~~~~

PyTorch Dataset and DataLoaders for the images made by preprocess.py.
"""

import random
from pathlib import Path

from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms

# the position in this list is the label number the model learns
CLASSES = ["glioma", "meningioma", "pituitary"]

# ImageNet statistics, because ConvNeXt starts from ImageNet weights
MEAN = (0.485, 0.456, 0.406)
STD = (0.229, 0.224, 0.225)


def build_transforms(image_size, train):
    steps = [
        # the images are grayscale but the models expect 3 channels,
        # so the same channel is repeated three times
        transforms.Grayscale(num_output_channels=3),
        transforms.Resize((image_size, image_size)),
    ]
    if train:
        # small random changes, so the model does not memorise the images
        steps += [
            transforms.RandomHorizontalFlip(),
            transforms.RandomRotation(10),
        ]
    steps += [transforms.ToTensor(), transforms.Normalize(MEAN, STD)]
    return transforms.Compose(steps)


class BrainTumorDataset(Dataset):
    """Returns (image tensor, label number) for one split."""

    def __init__(self, data_dir, split, image_size, limit=None, seed=42):
        self.transform = build_transforms(image_size, train=(split == "train"))

        self.samples = []
        for label, class_name in enumerate(CLASSES):
            folder = Path(data_dir) / split / class_name
            self.samples += [(path, label) for path in sorted(folder.glob("*.png"))]
        if not self.samples:
            raise FileNotFoundError(
                f"no images in {data_dir}/{split}, run data_pipeline.preprocess first"
            )

        # a small random subset, only for quick tests
        if limit is not None and limit < len(self.samples):
            self.samples = random.Random(seed).sample(self.samples, limit)

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):
        path, label = self.samples[index]
        with Image.open(path) as image:
            return self.transform(image), label


def build_dataloader(data_dir, split, image_size, batch_size,
                     workers=0, limit=None, seed=42):
    dataset = BrainTumorDataset(data_dir, split, image_size, limit, seed)
    is_train = split == "train"

    # BatchNorm cannot train on a batch with one image, so skip such a leftover
    drop_last = is_train and len(dataset) % batch_size == 1

    # persistent workers stay alive between epochs, starting them again is slow
    return DataLoader(dataset, batch_size=batch_size, shuffle=is_train,
                      num_workers=workers, persistent_workers=workers > 0,
                      drop_last=drop_last)
