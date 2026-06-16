from pathlib import Path

import torch
from PIL import Image
from torchvision import transforms

from brain_mri_ai.models.model_2d import TumorDetectionModel2D


PROJECT_ROOT = Path(__file__).resolve().parents[1]


def build_inference_transform(image_size: int):
    return transforms.Compose([
        transforms.Resize((image_size, image_size)),
        transforms.ToTensor(),
    ])


def load_2d_model(checkpoint_path: str, device: str):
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
def infer_single_image_2d(image_path: str, checkpoint_path: str, device: str):
    model, config = load_2d_model(checkpoint_path, device)

    image_size = config["data"]["image_size"]
    class_names = config["data"]["class_names"]

    transform = build_inference_transform(image_size)

    image = Image.open(image_path).convert("RGB")
    image_tensor = transform(image).unsqueeze(0).to(device)

    outputs = model(image_tensor)
    probabilities = torch.softmax(outputs, dim=1)

    pred_idx = torch.argmax(probabilities, dim=1).item()
    confidence = probabilities[0, pred_idx].item()
    predicted_class = class_names[pred_idx]

    return {
        "image_path": image_path,
        "predicted_class": predicted_class,
        "confidence": confidence,
        "all_probabilities": {
            class_names[i]: probabilities[0, i].item() for i in range(len(class_names))
        },
        "checkpoint_path": checkpoint_path,
    }