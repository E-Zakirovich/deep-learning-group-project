"""
preprocess.py
~~~~~~~~~~~~~

Turns the .mat files into PNG images, sorted by split and class:

    dataset/
    ├── train/{glioma, meningioma, pituitary}/
    ├── val/{glioma, meningioma, pituitary}/
    ├── test/{glioma, meningioma, pituitary}/
    └── split.csv      which patient and split every image belongs to

The original .mat files are only read, never changed. Run it once:

    python -m data_pipeline.preprocess --mat-dir path/to/mat/files
"""

import argparse
import csv
from collections import Counter
from pathlib import Path

import numpy as np
from PIL import Image

import configs
from data_pipeline.decode import LABEL_NAMES, read_image, read_info
from data_pipeline.split import split_patients


def to_uint8(image):
    """
    Scale one slice to 0..255 using its own minimum and maximum.

    The brightest value is very different from file to file, so dividing all
    of them by the same number would leave many images almost black.
    """
    image = image.astype(np.float32)
    low, high = image.min(), image.max()
    if high == low:
        return np.zeros(image.shape, dtype=np.uint8)
    return ((image - low) / (high - low) * 255).round().astype(np.uint8)


def find_mat_files(mat_dir):
    # the slices are named 1.mat ... 3064.mat; this skips cvind.mat
    files = [p for p in Path(mat_dir).rglob("*.mat") if p.stem.isdigit()]
    return sorted(files, key=lambda p: int(p.stem))


def prepare_dataset(mat_dir, out_dir, seed):
    out_dir = Path(out_dir)
    # images from an older split would mix the patients, so start from nothing
    if out_dir.exists() and any(out_dir.iterdir()):
        raise SystemExit(f"{out_dir} is not empty, delete it first")

    files = find_mat_files(mat_dir)
    if not files:
        raise SystemExit(f"no numbered .mat files found in {mat_dir}")

    records = [(path, *read_info(path)) for path in files]
    split_of = split_patients(records, seed=seed)

    for split in ("train", "val", "test"):
        for class_name in LABEL_NAMES.values():
            (out_dir / split / class_name).mkdir(parents=True, exist_ok=True)

    with open(out_dir / "split.csv", "w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["file", "class", "patient_id", "split"])

        for i, (path, class_name, patient_id) in enumerate(records, start=1):
            split = split_of[patient_id]
            name = f"{split}/{class_name}/{path.stem}.png"
            # a 2D uint8 array is saved as a grayscale PNG
            Image.fromarray(to_uint8(read_image(path))).save(out_dir / name)
            writer.writerow([name, class_name, patient_id, split])
            if i % 500 == 0:
                print(f"saved {i}/{len(records)} images")

    print_summary(records, split_of)


def print_summary(records, split_of):
    images = Counter((split_of[pid], name) for _, name, pid in records)
    patients = Counter(split_of.values())

    print(f"\n{'split':<7}{'patients':>9}{'images':>8}   images per class")
    for split in ("train", "val", "test"):
        per_class = {name: images[split, name] for name in LABEL_NAMES.values()}
        print(f"{split:<7}{patients[split]:>9}{sum(per_class.values()):>8}   {per_class}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Convert the .mat files to PNG images.")
    parser.add_argument("--mat-dir", required=True, help="folder with the .mat files")
    parser.add_argument("--out-dir", default=configs.DATASET_DIR, help="where to save the images")
    parser.add_argument("--seed", type=int, default=configs.SEED, help="seed for the patient split")
    args = parser.parse_args()

    prepare_dataset(args.mat_dir, args.out_dir, args.seed)
