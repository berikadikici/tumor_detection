from pathlib import Path
from typing import Dict, List, Tuple, Optional

import nibabel as nib
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import Dataset


class Dataset3D(Dataset):
    def __init__(
        self,
        root_dir: str,
        modalities: List[str] = None,
        spatial_size: Tuple[int, int, int] = (128, 128, 96),
        use_binary_mask: bool = False,
    ):
        self.root_dir = Path(root_dir)
        self.modalities = modalities or ["t1", "t1ce", "t2", "flair"]
        self.spatial_size = spatial_size
        self.use_binary_mask = use_binary_mask

        self.samples = self._discover_samples()

        if len(self.samples) == 0:
            raise ValueError(f"No valid BraTS samples found in: {self.root_dir}")

    def _find_file(self, patient_dir: Path, patient_id: str, suffix: str) -> Optional[Path]:
        candidates = [
            patient_dir / f"{patient_id}_{suffix}.nii.gz",
            patient_dir / f"{patient_id}_{suffix}.nii",
        ]
        for path in candidates:
            if path.exists():
                return path
        return None

    def _discover_samples(self) -> List[Dict[str, str]]:
        if not self.root_dir.exists():
            raise FileNotFoundError(f"3D dataset root not found: {self.root_dir}")

        samples = []

        for patient_dir in sorted(self.root_dir.iterdir()):
            if not patient_dir.is_dir():
                continue

            patient_id = patient_dir.name

            if not patient_id.startswith("BraTS20_Training_"):
                continue

            sample = {"patient_id": patient_id}
            is_valid = True

            for modality in self.modalities:
                file_path = self._find_file(patient_dir, patient_id, modality)
                if file_path is None:
                    is_valid = False
                    break
                sample[modality] = str(file_path)

            seg_path = self._find_file(patient_dir, patient_id, "seg")
            if seg_path is None:
                is_valid = False
            else:
                sample["seg"] = str(seg_path)

            if is_valid:
                samples.append(sample)

        return samples

    @staticmethod
    def _load_nifti(file_path: str) -> np.ndarray:
        volume = nib.load(file_path).get_fdata()
        return volume.astype(np.float32)

    @staticmethod
    def _normalize_nonzero(volume: np.ndarray) -> np.ndarray:
        mask = volume > 0
        if np.any(mask):
            mean = volume[mask].mean()
            std = volume[mask].std()
            if std > 0:
                volume[mask] = (volume[mask] - mean) / std
            else:
                volume[mask] = volume[mask] - mean
        return volume

    @staticmethod
    def _remap_brats_mask_for_training(mask: np.ndarray) -> np.ndarray:
        """
        Original BraTS labels:
            0 = background
            1 = necrotic / non-enhancing tumor core
            2 = edema
            4 = enhancing tumor

        Training labels:
            0 -> 0
            1 -> 1
            2 -> 2
            4 -> 3
        """
        remapped = np.zeros_like(mask, dtype=np.int64)
        remapped[mask == 1] = 1
        remapped[mask == 2] = 2
        remapped[mask == 4] = 3
        return remapped

    def _resize_image(self, image: torch.Tensor) -> torch.Tensor:
        image = image.unsqueeze(0)  # [1, C, D, H, W]
        image = F.interpolate(
            image,
            size=self.spatial_size,
            mode="trilinear",
            align_corners=False,
        )
        return image.squeeze(0)

    def _resize_mask(self, mask: torch.Tensor) -> torch.Tensor:
        mask = mask.unsqueeze(0).float()  # [1, 1, D, H, W]
        mask = F.interpolate(
            mask,
            size=self.spatial_size,
            mode="nearest",
        )
        return mask.squeeze(0).long()

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int):
        sample = self.samples[idx]

        image_volumes = []
        for modality in self.modalities:
            vol = self._load_nifti(sample[modality])
            vol = self._normalize_nonzero(vol)
            image_volumes.append(vol)

        image = np.stack(image_volumes, axis=0)  # [C, D, H, W]

        mask = self._load_nifti(sample["seg"])

        if self.use_binary_mask:
            mask = (mask > 0).astype(np.int64)
        else:
            mask = self._remap_brats_mask_for_training(mask)

        image = torch.tensor(image, dtype=torch.float32)
        mask = torch.tensor(mask, dtype=torch.long).unsqueeze(0)  # [1, D, H, W]

        image = self._resize_image(image)
        mask = self._resize_mask(mask)

        return {
            "image": image,
            "mask": mask,
            "patient_id": sample["patient_id"],
        }


# Import uyumluluğu bozulmasın diye alias bırakıyoruz
BraTS3DDataset = Dataset3D