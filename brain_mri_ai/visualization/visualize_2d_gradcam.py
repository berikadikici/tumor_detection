from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
import matplotlib.pyplot as plt

from brain_mri_ai.models.model_2d import TumorDetectionModel2D


PROJECT_ROOT = Path("/Users/berikadikici/PycharmProjects/tumor_detection/brain_mri_ai")


def preprocess_image(image_path, image_size=224):
    image = Image.open(image_path).convert("RGB")
    image = image.resize((image_size, image_size))

    image_np = np.array(image).astype(np.float32) / 255.0
    image_tensor = torch.tensor(image_np, dtype=torch.float32).permute(2, 0, 1).unsqueeze(0)

    return image, image_tensor


def load_model(checkpoint_path, device):
    checkpoint = torch.load(checkpoint_path, map_location=device)
    config = checkpoint["config"]

    model = TumorDetectionModel2D(
        model_name=config["model"]["name"],
        num_classes=config["model"]["num_classes"],
        pretrained=False,
        in_channels=config["model"]["in_channels"],
    )

    model.load_state_dict(checkpoint["model_state_dict"])
    model.to(device)
    model.eval()

    return model, config


def visualize_gradcam(image_path, checkpoint_path, device):
    model, config = load_model(checkpoint_path, device)

    image_size = config["data"]["image_size"]
    original_image, image_tensor = preprocess_image(image_path, image_size=image_size)
    image_tensor = image_tensor.to(device)

    gradients = []
    activations = []

    def forward_hook(module, inp, out):
        activations.clear()
        activations.append(out)

    def backward_hook(module, grad_in, grad_out):
        gradients.clear()
        gradients.append(grad_out[0])

    # EfficientNet timm model için güvenli hedef katman
    target_layer = model.model.conv_head

    forward_handle = target_layer.register_forward_hook(forward_hook)
    backward_handle = target_layer.register_full_backward_hook(backward_hook)

    output = model(image_tensor)
    pred_class = torch.argmax(output, dim=1).item()

    model.zero_grad()
    output[0, pred_class].backward()

    if not activations or not gradients:
        forward_handle.remove()
        backward_handle.remove()
        raise RuntimeError("Grad-CAM hooks did not capture activations/gradients.")

    grads = gradients[0]          # [B, C, H, W]
    acts = activations[0]         # [B, C, H, W]

    weights = torch.mean(grads, dim=(2, 3), keepdim=True)   # [B, C, 1, 1]
    cam = torch.sum(weights * acts, dim=1)                  # [B, H, W]
    cam = F.relu(cam)

    cam = cam.squeeze().detach().cpu().numpy()

    if cam.max() > cam.min():
        cam = (cam - cam.min()) / (cam.max() - cam.min())
    else:
        cam = np.zeros_like(cam, dtype=np.float32)

    cam = cv2.resize(cam, (image_size, image_size))

    heatmap = cv2.applyColorMap(np.uint8(255 * cam), cv2.COLORMAP_JET)
    heatmap = cv2.cvtColor(heatmap, cv2.COLOR_BGR2RGB)

    overlay = 0.5 * np.array(original_image) + 0.5 * heatmap
    overlay = np.clip(overlay, 0, 255).astype(np.uint8)

    output_dir = PROJECT_ROOT / "outputs" / "2d_visualizations"
    output_dir.mkdir(parents=True, exist_ok=True)

    save_path = output_dir / f"{Path(image_path).stem}_gradcam.png"

    plt.figure(figsize=(6, 6))
    plt.imshow(overlay)
    plt.axis("off")
    plt.title("Grad-CAM Tumor Attention")
    plt.savefig(save_path, bbox_inches="tight", pad_inches=0.1)
    plt.close()

    forward_handle.remove()
    backward_handle.remove()

    return str(save_path)