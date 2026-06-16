import os
import shutil
import random
from pathlib import Path

random.seed(42)

DATASET_PATH = "data/brain_tumor_dataset"
TRAIN_PATH = "data/train"
VAL_PATH = "data/val"

SPLIT_RATIO = 0.8


def create_dirs():
    for split in ["train", "val"]:
        for cls in ["no", "yes"]:
            Path(f"data/{split}/{cls}").mkdir(parents=True, exist_ok=True)


def split_class(class_name):
    source_dir = Path(DATASET_PATH) / class_name
    images = list(source_dir.glob("*"))

    random.shuffle(images)

    split_idx = int(len(images) * SPLIT_RATIO)

    train_imgs = images[:split_idx]
    val_imgs = images[split_idx:]

    for img in train_imgs:
        shutil.copy(img, Path(TRAIN_PATH) / class_name / img.name)

    for img in val_imgs:
        shutil.copy(img, Path(VAL_PATH) / class_name / img.name)


def main():
    create_dirs()
    split_class("no")
    split_class("yes")
    print("Dataset split completed.")


if __name__ == "__main__":
    main()