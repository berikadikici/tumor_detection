from pathlib import Path

import torch
from torch.utils.data import DataLoader
from torchvision import transforms
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix

from brain_mri_ai.datasets.dataset_2d import BrainMRIDataset2D
from brain_mri_ai.models.model_2d import TumorDetectionModel2D


PROJECT_ROOT = Path(__file__).resolve().parents[1]


def build_eval_transform(image_size: int):
    return transforms.Compose([
        transforms.Resize((image_size, image_size)),
        transforms.ToTensor(),
    ])


def load_model_from_checkpoint(checkpoint_path: str, device: str):
    checkpoint = torch.load(checkpoint_path, map_location=device)

    config = checkpoint["config"]

    model = TumorDetectionModel2D(
        model_name=config["model"]["name"],
        num_classes=config["model"]["num_classes"],
        pretrained=False,
        in_channels=config["model"]["in_channels"],
    ).to(device)

    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    return model, config


@torch.no_grad()
def evaluate_2d(checkpoint_path: str, device: str):
    model, config = load_model_from_checkpoint(checkpoint_path, device)

    image_size = config["data"]["image_size"]
    class_names = config["data"]["class_names"]

    val_dir = PROJECT_ROOT / "data" / "val"
    transform = build_eval_transform(image_size)

    dataset = BrainMRIDataset2D(
        root_dir=str(val_dir),
        class_names=class_names,
        transform=transform,
    )

    dataloader = DataLoader(
        dataset,
        batch_size=8,
        shuffle=False,
        num_workers=0,
    )

    all_preds = []
    all_labels = []
    all_probs = []

    for images, labels in dataloader:
        images = images.to(device)
        labels = labels.to(device)

        outputs = model(images)
        probs = torch.softmax(outputs, dim=1)
        preds = torch.argmax(outputs, dim=1)

        all_preds.extend(preds.cpu().tolist())
        all_labels.extend(labels.cpu().tolist())

        # positive class probability = "yes" = index 1
        all_probs.extend(probs[:, 1].cpu().tolist())

    results = {
        "accuracy": accuracy_score(all_labels, all_preds),
        "precision": precision_score(all_labels, all_preds, average="binary", zero_division=0),
        "recall": recall_score(all_labels, all_preds, average="binary", zero_division=0),
        "f1": f1_score(all_labels, all_preds, average="binary", zero_division=0),
        "confusion_matrix": confusion_matrix(all_labels, all_preds).tolist(),
        "class_names": class_names,
        "y_true": all_labels,
        "y_prob": all_probs,
    }

    return results