from pathlib import Path
from typing import List, Tuple

from PIL import Image
import torch
from torch.utils.data import Dataset


class BrainMRIDataset2D(Dataset):
    def __init__(self, root_dir: str, class_names: List[str], transform=None):
        self.root_dir = Path(root_dir)
        self.class_names = class_names
        self.transform = transform

        self.samples: List[Tuple[str, int]] = []
        self.class_to_idx = {class_name: idx for idx, class_name in enumerate(class_names)}

        self._load_samples()

    def _load_samples(self):
        if not self.root_dir.exists():
            raise FileNotFoundError(f"Dataset directory not found: {self.root_dir}")

        allowed_exts = {".png", ".jpg", ".jpeg", ".bmp"}

        for class_name in self.class_names:
            class_dir = self.root_dir / class_name

            if not class_dir.exists():
                raise FileNotFoundError(f"Class folder not found: {class_dir}")

            for image_path in class_dir.rglob("*"):
                if image_path.suffix.lower() in allowed_exts:
                    self.samples.append((str(image_path), self.class_to_idx[class_name]))

        if len(self.samples) == 0:
            raise ValueError(f"No image files found in {self.root_dir}")

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int):
        image_path, label = self.samples[idx]

        image = Image.open(image_path).convert("RGB")

        if self.transform is not None:
            image = self.transform(image)

        label = torch.tensor(label, dtype=torch.long)

        return image, label