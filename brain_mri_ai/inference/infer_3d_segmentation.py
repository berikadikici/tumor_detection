from pathlib import Path

import nibabel as nib
import numpy as np
import torch
import torch.nn.functional as F

from brain_mri_ai.models.model_3d_segmentation import TumorSegmentationModel3D


PROJECT_ROOT = Path("/Users/berikadikici/PycharmProjects/tumor_detection/brain_mri_ai")


def _load_nifti(file_path: str) -> np.ndarray:
    volume = nib.load(file_path).get_fdata()
    return volume.astype(np.float32)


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


def _resize_image(image: torch.Tensor, spatial_size):
    image = image.unsqueeze(0)  # [1, C, D, H, W]
    image = F.interpolate(
        image,
        size=spatial_size,
        mode="trilinear",
        align_corners=False,
    )
    return image


def _resize_mask_back(mask: torch.Tensor, original_shape):
    mask = F.interpolate(
        mask.float(),
        size=original_shape,
        mode="nearest",
    )
    return mask


def _find_case_files(case_dir: Path, modalities):
    patient_id = case_dir.name
    files = {}

    for modality in modalities:
        nii_gz = case_dir / f"{patient_id}_{modality}.nii.gz"
        nii = case_dir / f"{patient_id}_{modality}.nii"

        if nii_gz.exists():
            files[modality] = nii_gz
        elif nii.exists():
            files[modality] = nii
        else:
            raise FileNotFoundError(f"Missing modality file for {modality} in {case_dir}")

    return patient_id, files


def _map_train_label_to_brats_label(pred_mask: np.ndarray) -> np.ndarray:
    """
    Train labels:
        0,1,2,3
    Output / BraTS labels:
        0,1,2,4
    """
    mapped = np.zeros_like(pred_mask, dtype=np.uint8)
    mapped[pred_mask == 1] = 1
    mapped[pred_mask == 2] = 2
    mapped[pred_mask == 3] = 4
    return mapped


def _get_dominant_tumor_class(pred_mask_brats: np.ndarray):
    """
    Sadece en baskın tek sınıfı döner.
    """
    class_mapping = {
        1: "Necrotic / Non-Enhancing Tumor Core",
        2: "Edema",
        4: "Enhancing Tumor",
    }

    total_tumor_voxels = int((pred_mask_brats > 0).sum())

    if total_tumor_voxels == 0:
        return None, 0, 0.0

    best_label = None
    best_voxel_count = 0

    for label_value in [1, 2, 4]:
        voxel_count = int((pred_mask_brats == label_value).sum())
        if voxel_count > best_voxel_count:
            best_voxel_count = voxel_count
            best_label = label_value

    if best_label is None or best_voxel_count == 0:
        return None, 0, 0.0

    class_name = class_mapping[best_label]
    class_ratio = best_voxel_count / total_tumor_voxels

    return class_name, best_voxel_count, round(class_ratio, 4)


def load_3d_model(checkpoint_path: str, device: str):
    checkpoint = torch.load(checkpoint_path, map_location=device)
    config = checkpoint["config"]

    model = TumorSegmentationModel3D(
        in_channels=config["model"]["in_channels"],
        out_channels=config["model"]["out_channels"],
    ).to(device)

    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    return model, config


@torch.no_grad()
def infer_3d_segmentation(case_dir: str, checkpoint_path: str, device: str):
    model, config = load_3d_model(checkpoint_path, device)

    modalities = config["data"]["modalities"]
    spatial_size = tuple(config["data"]["spatial_size"])
    threshold_voxels = config["task"]["tumor_presence_threshold"]

    case_dir = Path(case_dir)
    patient_id, case_files = _find_case_files(case_dir, modalities)

    image_volumes = []
    original_shape = None

    for modality in modalities:
        vol = _load_nifti(str(case_files[modality]))
        vol = _normalize_nonzero(vol)

        if original_shape is None:
            original_shape = vol.shape

        image_volumes.append(vol)

    image = np.stack(image_volumes, axis=0)  # [C, D, H, W]
    image_tensor = torch.tensor(image, dtype=torch.float32)
    image_tensor = _resize_image(image_tensor, spatial_size).to(device)  # [1, C, D, H, W]

    logits = model(image_tensor)  # [1, 4, D, H, W]
    pred = torch.argmax(logits, dim=1, keepdim=True)  # [1, 1, D, H, W]

    pred_resized = _resize_mask_back(pred, original_shape)  # [1, 1, D, H, W]
    pred_mask_train = pred_resized.squeeze().cpu().numpy().astype(np.uint8)  # 0,1,2,3

    pred_mask_brats = _map_train_label_to_brats_label(pred_mask_train)

    tumor_voxel_count = int((pred_mask_brats > 0).sum())
    tumor_detected = tumor_voxel_count >= threshold_voxels

    dominant_class, dominant_class_voxels, dominant_class_ratio = _get_dominant_tumor_class(pred_mask_brats)

    output_dir = PROJECT_ROOT / "outputs" / "3d_predictions"
    output_dir.mkdir(parents=True, exist_ok=True)

    reference_nii = nib.load(str(case_files[modalities[0]]))
    save_path = output_dir / f"{patient_id}_pred_mask.nii.gz"

    pred_nii = nib.Nifti1Image(
        pred_mask_brats.astype(np.uint8),
        affine=reference_nii.affine,
        header=reference_nii.header
    )
    nib.save(pred_nii, str(save_path))

    return {
        "patient_id": patient_id,
        "tumor_detected": tumor_detected,
        "tumor_voxel_count": tumor_voxel_count,
        "tumor_class": dominant_class,
        "tumor_class_voxels": dominant_class_voxels,
        "tumor_class_ratio": dominant_class_ratio,
        "pred_mask_path": str(save_path),
        "original_shape": original_shape,
    }