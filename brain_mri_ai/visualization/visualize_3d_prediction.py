from pathlib import Path

import matplotlib.pyplot as plt
import nibabel as nib
import numpy as np


PROJECT_ROOT = Path("/Users/berikadikici/PycharmProjects/tumor_detection/brain_mri_ai")


def load_nifti(file_path: str) -> np.ndarray:
    return nib.load(file_path).get_fdata()


def normalize_for_display(volume: np.ndarray) -> np.ndarray:
    volume = volume.astype(np.float32)
    v_min = np.min(volume)
    v_max = np.max(volume)

    if v_max > v_min:
        volume = (volume - v_min) / (v_max - v_min)
    else:
        volume = np.zeros_like(volume, dtype=np.float32)

    return volume


def visualize_3d_prediction(case_dir: str, pred_mask_path: str, modality: str = "flair"):
    case_dir = Path(case_dir)
    patient_id = case_dir.name

    flair_nii = case_dir / f"{patient_id}_{modality}.nii"
    flair_nii_gz = case_dir / f"{patient_id}_{modality}.nii.gz"

    if flair_nii.exists():
        image_path = flair_nii
    elif flair_nii_gz.exists():
        image_path = flair_nii_gz
    else:
        raise FileNotFoundError(f"Could not find {modality} image for {patient_id}")

    image = load_nifti(str(image_path))
    pred_mask = load_nifti(pred_mask_path)

    if image.shape != pred_mask.shape:
        raise ValueError(
            f"Image and predicted mask shapes do not match: {image.shape} vs {pred_mask.shape}"
        )

    # En fazla tümör görülen slice'ı bul
    tumor_per_slice = pred_mask.sum(axis=(0, 1))
    best_slice_idx = int(np.argmax(tumor_per_slice))

    image_slice = image[:, :, best_slice_idx]
    mask_slice = pred_mask[:, :, best_slice_idx]

    image_slice = normalize_for_display(image_slice)

    plt.figure(figsize=(8, 8))
    plt.imshow(image_slice, cmap="gray")
    plt.imshow(mask_slice, cmap="Reds", alpha=0.35)
    plt.title(f"{patient_id} | {modality.upper()} | Slice {best_slice_idx}")
    plt.axis("off")

    output_dir = PROJECT_ROOT / "outputs" / "3d_visualizations"
    output_dir.mkdir(parents=True, exist_ok=True)

    save_path = output_dir / f"{patient_id}_{modality}_overlay.png"
    plt.savefig(save_path, bbox_inches="tight", pad_inches=0.1)
    plt.close()

    return {
        "patient_id": patient_id,
        "slice_index": best_slice_idx,
        "save_path": str(save_path),
    }