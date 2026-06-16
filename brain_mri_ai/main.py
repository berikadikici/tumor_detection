import argparse
from pathlib import Path

import torch

from brain_mri_ai.utils.config import load_yaml_config, merge_configs
from brain_mri_ai.utils.seed import set_seed
from brain_mri_ai.utils.helpers import detect_mri_dimension
from brain_mri_ai.training.train_2d import train_2d
from brain_mri_ai.training.train_3d_segmentation import train_3d_segmentation
from brain_mri_ai.inference.pipeline import infer_single_image_2d
from brain_mri_ai.inference.infer_3d_segmentation import infer_3d_segmentation
from brain_mri_ai.evaluation.evaluate_2d import evaluate_2d
from brain_mri_ai.evaluation.plot_confusion_matrix import plot_confusion_matrix
from brain_mri_ai.evaluation.save_metrics import save_metrics_2d
from brain_mri_ai.evaluation.plot_curves_2d import plot_curves_2d
from brain_mri_ai.visualization.visualize_3d_prediction import visualize_3d_prediction
from brain_mri_ai.visualization.visualize_2d_gradcam import visualize_gradcam


PROJECT_ROOT = Path(__file__).resolve().parent


def select_device(device_name: str) -> str:
    if device_name == "auto":
        if torch.cuda.is_available():
            return "cuda"
        if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            return "mps"
        return "cpu"

    if device_name == "cuda":
        if torch.cuda.is_available():
            return "cuda"
        print("CUDA requested but not available. Falling back.")

    if device_name == "mps":
        if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            return "mps"
        print("MPS requested but not available. Falling back.")

    return "cpu"


def main():
    parser = argparse.ArgumentParser(description="Brain MRI Analysis Pipeline")
    parser.add_argument("--input", type=str, required=True, help="Path to MRI file or 3D case directory")
    parser.add_argument(
        "--mode",
        type=str,
        default="infer",
        choices=[
            "infer",
            "train_2d",
            "infer_2d",
            "eval_2d",
            "visualize_2d_gradcam",
            "train_3d_segmentation",
            "infer_3d_segmentation",
            "visualize_3d_prediction",
        ],
        help="Run mode",
    )
    args = parser.parse_args()

    base_config = load_yaml_config(PROJECT_ROOT / "configs" / "config_base.yaml")
    config_2d = load_yaml_config(PROJECT_ROOT / "configs" / "config_2d.yaml")
    config_3d = load_yaml_config(PROJECT_ROOT / "configs" / "config_3d.yaml")

    set_seed(base_config["project"]["seed"])

    device = select_device(base_config["project"]["device"])
    print(f"Using device: {device}")

    input_path = Path(args.input)

    if args.mode in ["infer_3d_segmentation", "visualize_3d_prediction"] and input_path.is_dir():
        mri_dimension = "3d"
    else:
        mri_dimension = detect_mri_dimension(args.input)

    print(f"Detected MRI type: {mri_dimension}")

    if mri_dimension == "2d":
        final_config = merge_configs(base_config, config_2d)
        print("Routing to 2D tumor detection branch...")

        if args.mode == "train_2d":
            train_2d(final_config, device)

        elif args.mode == "infer_2d":
            checkpoint_path = PROJECT_ROOT / "checkpoints" / "best_2d_model.pth"

            if not checkpoint_path.exists():
                raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")

            result = infer_single_image_2d(
                image_path=args.input,
                checkpoint_path=str(checkpoint_path),
                device=device,
            )

            print("\n2D Inference Result")
            print(f"Image: {result['image_path']}")
            print(f"Prediction: {result['predicted_class']}")
            print(f"Confidence: {result['confidence']:.4f}")
            print("Class probabilities:")
            for class_name, prob in result["all_probabilities"].items():
                print(f"  {class_name}: {prob:.4f}")
            print(f"Checkpoint: {result['checkpoint_path']}")

        elif args.mode == "eval_2d":
            checkpoint_path = PROJECT_ROOT / "checkpoints" / "best_2d_model.pth"

            if not checkpoint_path.exists():
                raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")

            results = evaluate_2d(
                checkpoint_path=str(checkpoint_path),
                device=device,
            )

            print("\n2D Evaluation Results")
            print(f"Accuracy : {results['accuracy']:.4f}")
            print(f"Precision: {results['precision']:.4f}")
            print(f"Recall   : {results['recall']:.4f}")
            print(f"F1 Score : {results['f1']:.4f}")
            print(f"Classes  : {results['class_names']}")
            print("Confusion Matrix:")
            for row in results["confusion_matrix"]:
                print(row)

            case_id = input_path.stem
            metrics_dir = PROJECT_ROOT / "outputs" / "metrics" / case_id
            metrics_dir.mkdir(parents=True, exist_ok=True)

            plot_confusion_matrix(
                results["confusion_matrix"],
                results["class_names"],
                save_path=metrics_dir / "confusion_matrix.png"
            )

            save_metrics_2d(
                results,
                save_path=metrics_dir / "metrics.json"
            )

            plot_curves_2d(
                results["y_true"],
                results["y_prob"],
                save_dir=metrics_dir
            )

        elif args.mode == "visualize_2d_gradcam":
            checkpoint_path = PROJECT_ROOT / "checkpoints" / "best_2d_model.pth"

            if not checkpoint_path.exists():
                raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")

            save_path = visualize_gradcam(
                args.input,
                str(checkpoint_path),
                device
            )

            print("\n2D GradCAM Visualization")
            print(f"Saved image: {save_path}")

        else:
            print(final_config)

    elif mri_dimension == "3d":
        final_config = merge_configs(base_config, config_3d)
        print("Routing to 3D segmentation branch...")

        if args.mode == "train_3d_segmentation":
            train_3d_segmentation(final_config, device)

        elif args.mode == "infer_3d_segmentation":
            checkpoint_path = PROJECT_ROOT / "checkpoints" / "best_3d_segmentation_model.pth"

            if not checkpoint_path.exists():
                raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")

            result = infer_3d_segmentation(
                case_dir=args.input,
                checkpoint_path=str(checkpoint_path),
                device=device,
            )

            print("\n3D Inference Result")
            print(f"Patient ID        : {result['patient_id']}")
            print(f"Tumor detected    : {result['tumor_detected']}")
            print(f"Tumor voxel count : {result['tumor_voxel_count']}")
            print(f"Tumor class       : {result['tumor_class']}")
            print(f"Class voxel count : {result['tumor_class_voxels']}")
            print(f"Class ratio       : {result['tumor_class_ratio']}")
            print(f"Original shape    : {result['original_shape']}")
            print(f"Prediction mask   : {result['pred_mask_path']}")


        elif args.mode == "visualize_3d_prediction":
            pred_mask_path = PROJECT_ROOT / "outputs" / "3d_predictions" / f"{input_path.name}_pred_mask.nii.gz"

            if not pred_mask_path.exists():
                raise FileNotFoundError(f"Prediction mask not found: {pred_mask_path}")

            result = visualize_3d_prediction(
                case_dir=args.input,
                pred_mask_path=str(pred_mask_path)
            )

            print("\n3D Visualization Result")
            print(f"Patient ID : {result['patient_id']}")
            print(f"Slice used : {result['slice_index']}")
            print(f"Saved image: {result['save_path']}")

        else:
            print(final_config)

    else:
        raise ValueError("Unknown MRI dimension")


if __name__ == "__main__":
    main()