from pathlib import Path
from PIL import Image
import nibabel as nib
import numpy as np


def get_file_extension(file_path: str) -> str:
    path = Path(file_path)
    if path.name.endswith(".nii.gz"):
        return ".nii.gz"
    return path.suffix.lower()


def detect_mri_dimension(file_path: str) -> str:
    """
    MRI dosyasının 2D mi 3D mi olduğunu anlamaya çalışır.
    Önce uzantıya bakar, sonra veri shape'ini kontrol eder.
    """
    ext = get_file_extension(file_path)

    if ext in [".png", ".jpg", ".jpeg", ".bmp"]:
        image = Image.open(file_path)
        arr = np.array(image)

        if arr.ndim in [2, 3]:
            return "2d"

    elif ext in [".nii", ".nii.gz"]:
        nii = nib.load(file_path)
        arr = nii.get_fdata()

        if arr.ndim == 3:
            return "3d"
        elif arr.ndim == 4:
            return "3d"

    raise ValueError(f"Unsupported or invalid MRI input: {file_path}")