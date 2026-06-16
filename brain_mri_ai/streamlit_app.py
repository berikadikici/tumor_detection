import sys
import time
from pathlib import Path

import streamlit as st
import numpy as np
import nibabel as nib
import matplotlib.pyplot as plt

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.append(str(PROJECT_ROOT))

from brain_mri_ai.inference.pipeline import infer_single_image_2d
from brain_mri_ai.inference.infer_3d_segmentation import infer_3d_segmentation
from brain_mri_ai.visualization.visualize_2d_gradcam import visualize_gradcam


st.set_page_config(page_title="Brain MRI Tumor Analysis", layout="wide")
st.title("Brain MRI Tumor Analysis")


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


def find_modality_file(case_dir: Path, patient_id: str, modality: str = "flair") -> Path:
    nii_gz = case_dir / f"{patient_id}_{modality}.nii.gz"
    nii = case_dir / f"{patient_id}_{modality}.nii"

    if nii_gz.exists():
        return nii_gz
    if nii.exists():
        return nii

    raise FileNotFoundError(f"{modality} file not found for {patient_id}")


def render_overlay_slice(image_volume: np.ndarray, mask_volume: np.ndarray, slice_idx: int, fig_size=(4.2, 4.2)):
    image_slice = image_volume[:, :, slice_idx]
    mask_slice = mask_volume[:, :, slice_idx]

    image_slice = normalize_for_display(image_slice)

    fig, ax = plt.subplots(figsize=fig_size)
    ax.imshow(image_slice, cmap="gray")
    ax.imshow(mask_slice, cmap="Reds", alpha=0.35)
    ax.set_title(f"Slice {slice_idx}", fontsize=16)
    ax.axis("off")

    return fig


def pretty_2d_prediction(predicted_class: str) -> str:
    if predicted_class.lower() == "yes":
        return "Tumor Detected"
    if predicted_class.lower() == "no":
        return "No Tumor Detected"
    return predicted_class


analysis_type = st.radio(
    "Select Analysis Type",
    ["2D Tumor Classification", "3D Tumor Segmentation"]
)

device = "mps"


if analysis_type == "2D Tumor Classification":
    st.header("2D Tumor Classification")

    data_2d_root = PROJECT_ROOT / "brain_mri_ai" / "data" / "val"
    yes_dir = data_2d_root / "yes"
    no_dir = data_2d_root / "no"

    if not yes_dir.exists() or not no_dir.exists():
        st.error(f"2D dataset folders not found under: {data_2d_root}")
        st.stop()

    yes_images = [p for p in yes_dir.iterdir() if p.is_file()]
    no_images = [p for p in no_dir.iterdir() if p.is_file()]

    all_images = yes_images + no_images
    all_images = sorted(all_images, key=lambda p: p.name.lower())

    image_name_to_path = {p.name: p for p in all_images}
    image_names = list(image_name_to_path.keys())

    selected_image_name = st.selectbox("Select MRI Image", image_names)
    selected_image_path = image_name_to_path[selected_image_name]

    col1, col2 = st.columns(2)

    with col1:
        st.subheader("Input MRI")
        st.image(str(selected_image_path), width=350)

    if st.button("Run 2D Analysis"):
        try:
            checkpoint_path = PROJECT_ROOT / "brain_mri_ai" / "checkpoints" / "best_2d_model.pth"

            result = infer_single_image_2d(
                image_path=str(selected_image_path),
                checkpoint_path=str(checkpoint_path),
                device=device,
            )

            gradcam_path = visualize_gradcam(
                str(selected_image_path),
                str(checkpoint_path),
                device,
            )

            with col2:
                st.subheader("Prediction")
                st.write(f"Result: {pretty_2d_prediction(result['predicted_class'])}")
                st.write(f"Confidence: {round(result['confidence'], 4)}")

                st.subheader("GradCAM Visualization")
                st.image(str(gradcam_path), width=350)

        except Exception as e:
            st.error(f"2D analysis failed: {e}")


elif analysis_type == "3D Tumor Segmentation":
    st.header("3D Tumor Segmentation")

    data_root = PROJECT_ROOT / "brain_mri_ai" / "data" / "brats20"

    if not data_root.exists():
        st.error(f"3D data folder not found: {data_root}")
        st.stop()

    try:
        cases = sorted([
            d.name for d in data_root.iterdir()
            if d.is_dir() and d.name.startswith("BraTS20_Training_")
        ])
    except Exception as e:
        st.error(f"Could not read 3D dataset folder: {e}")
        st.stop()

    if not cases:
        st.warning("No BraTS cases found.")
        st.stop()

    selected_case = st.selectbox("Select Patient Case", cases)

    if st.button("Run 3D Analysis"):
        try:
            case_dir = data_root / selected_case
            checkpoint_path = PROJECT_ROOT / "brain_mri_ai" / "checkpoints" / "best_3d_segmentation_model.pth"

            result = infer_3d_segmentation(
                case_dir=str(case_dir),
                checkpoint_path=str(checkpoint_path),
                device=device,
            )

            st.session_state["case_dir"] = str(case_dir)
            st.session_state["pred_mask_path"] = result["pred_mask_path"]
            st.session_state["result_3d"] = result

        except Exception as e:
            st.error(f"3D analysis failed: {e}")

    if "result_3d" in st.session_state and "case_dir" in st.session_state and "pred_mask_path" in st.session_state:
        try:
            case_dir = Path(st.session_state["case_dir"])
            result = st.session_state["result_3d"]
            pred_mask_path = Path(st.session_state["pred_mask_path"])
            patient_id = case_dir.name

            flair_path = find_modality_file(case_dir, patient_id, "flair")

            flair_volume = load_nifti(str(flair_path))
            pred_mask_volume = load_nifti(str(pred_mask_path))

            total_slices = flair_volume.shape[2]
            default_slice = int(np.argmax(pred_mask_volume.sum(axis=(0, 1))))

            col1, col2 = st.columns([1, 1])

            with col1:
                st.subheader("Results")
                st.write(f"Tumor Detected: {result['tumor_detected']}")
                st.write(f"Dominant Tumor Class: {result['tumor_class']}")
                st.write(f"Class Voxel Count: {result['tumor_class_voxels']}")
                st.write(f"Class Ratio: {result['tumor_class_ratio']}")

            slice_idx = st.slider(
                "Select Slice",
                min_value=0,
                max_value=total_slices - 1,
                value=default_slice,
                step=1
            )

            fig = render_overlay_slice(
                flair_volume,
                pred_mask_volume,
                slice_idx,
                fig_size=(4.2, 4.2)
            )

            with col2:
                st.subheader("MRI Segmentation Overlay")
                st.pyplot(fig, clear_figure=True)

            st.markdown("---")
            st.subheader("Play as Video")

            anim_col1, anim_col2, anim_col3 = st.columns(3)

            with anim_col1:
                start_slice = st.number_input(
                    "Start Slice",
                    min_value=0,
                    max_value=total_slices - 1,
                    value=max(0, default_slice - 10),
                    step=1,
                )

            with anim_col2:
                end_slice = st.number_input(
                    "End Slice",
                    min_value=0,
                    max_value=total_slices - 1,
                    value=min(total_slices - 1, default_slice + 10),
                    step=1,
                )

            with anim_col3:
                frame_delay = st.slider(
                    "Frame Delay (seconds)",
                    min_value=0.05,
                    max_value=1.0,
                    value=0.15,
                    step=0.05,
                )

            control_col1, control_col2 = st.columns(2)

            with control_col1:
                reverse_play = st.checkbox("Reverse Play", value=False)

            with control_col2:
                loop_animation = st.checkbox("Loop Animation", value=False)

            if start_slice > end_slice:
                st.warning("Start Slice must be smaller than or equal to End Slice.")
            else:
                play_placeholder = st.empty()

                if st.button("Play Slice Animation"):
                    slice_sequence = list(range(int(start_slice), int(end_slice) + 1))

                    if reverse_play:
                        slice_sequence = list(reversed(slice_sequence))

                    max_loops = 3 if loop_animation else 1

                    for _ in range(max_loops):
                        for current_slice in slice_sequence:
                            anim_fig = render_overlay_slice(
                                flair_volume,
                                pred_mask_volume,
                                current_slice,
                                fig_size=(4.2, 4.2)
                            )
                            play_placeholder.pyplot(anim_fig, clear_figure=True)
                            time.sleep(frame_delay)

        except Exception as e:
            st.error(f"3D visualization failed: {e}")