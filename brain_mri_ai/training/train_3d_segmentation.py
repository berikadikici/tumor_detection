from pathlib import Path

import torch
from torch.utils.data import DataLoader, random_split
from monai.losses import DiceCELoss
from monai.metrics import DiceMetric
from monai.transforms import AsDiscrete
from tqdm import tqdm

from brain_mri_ai.datasets.dataset_3d import Dataset3D
from brain_mri_ai.models.model_3d_segmentation import TumorSegmentationModel3D


PROJECT_ROOT = Path("/Users/berikadikici/PycharmProjects/tumor_detection/brain_mri_ai")


def train_3d_segmentation(config: dict, device: str):
    data_root = PROJECT_ROOT / "data" / "brats20"

    modalities = config["data"]["modalities"]
    spatial_size = tuple(config["data"]["spatial_size"])
    use_binary_mask = config["data"]["use_binary_mask"]

    batch_size = config["training"]["batch_size"]
    epochs = config["training"]["epochs"]
    learning_rate = config["training"]["learning_rate"]
    weight_decay = config["training"]["weight_decay"]
    num_workers = config["training"]["num_workers"]

    full_dataset = Dataset3D(
        root_dir=str(data_root),
        modalities=modalities,
        spatial_size=spatial_size,
        use_binary_mask=use_binary_mask,
    )

    val_size = max(1, int(0.2 * len(full_dataset)))
    train_size = len(full_dataset) - val_size

    generator = torch.Generator().manual_seed(42)
    train_dataset, val_dataset = random_split(
        full_dataset,
        [train_size, val_size],
        generator=generator,
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
    )

    model = TumorSegmentationModel3D(
        in_channels=config["model"]["in_channels"],
        out_channels=config["model"]["out_channels"],
    ).to(device)

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=learning_rate,
        weight_decay=weight_decay,
    )

    num_classes = config["model"]["out_channels"]

    loss_fn = DiceCELoss(
        to_onehot_y=True,
        softmax=True,
        include_background=config["loss"]["include_background"],
    )

    dice_metric = DiceMetric(
        include_background=False,
        reduction="mean",
    )

    post_pred = AsDiscrete(argmax=True, to_onehot=num_classes)
    post_label = AsDiscrete(to_onehot=num_classes)

    checkpoint_dir = PROJECT_ROOT / "checkpoints"
    checkpoint_dir.mkdir(parents=True, exist_ok=True)

    best_val_dice = 0.0

    for epoch in range(1, epochs + 1):
        model.train()
        train_loss_total = 0.0

        for batch in tqdm(train_loader, desc=f"3D Train Epoch {epoch}", leave=False):
            images = batch["image"].to(device)          # [B, 4, D, H, W]
            masks = batch["mask"].to(device).long()     # [B, 1, D, H, W]

            optimizer.zero_grad()

            outputs = model(images)                     # [B, C, D, H, W]
            loss = loss_fn(outputs, masks)

            loss.backward()
            optimizer.step()

            train_loss_total += loss.item()

        avg_train_loss = train_loss_total / max(1, len(train_loader))

        model.eval()
        val_loss_total = 0.0
        dice_metric.reset()

        with torch.no_grad():
            for batch in tqdm(val_loader, desc=f"3D Val Epoch {epoch}", leave=False):
                images = batch["image"].to(device)
                masks = batch["mask"].to(device).long()

                outputs = model(images)
                loss = loss_fn(outputs, masks)
                val_loss_total += loss.item()

                preds_list = [post_pred(x) for x in outputs]
                labels_list = [post_label(x) for x in masks]
                dice_metric(y_pred=preds_list, y=labels_list)

        avg_val_loss = val_loss_total / max(1, len(val_loader))
        val_dice = dice_metric.aggregate().item()

        print(f"\n3D Epoch [{epoch}/{epochs}]")
        print(f"Train Loss: {avg_train_loss:.4f}")
        print(f"Val Loss  : {avg_val_loss:.4f}")
        print(f"Val Dice  : {val_dice:.4f}")

        if val_dice > best_val_dice:
            best_val_dice = val_dice
            checkpoint_path = checkpoint_dir / "best_3d_segmentation_model.pth"

            torch.save(
                {
                    "epoch": epoch,
                    "model_state_dict": model.state_dict(),
                    "optimizer_state_dict": optimizer.state_dict(),
                    "val_dice": best_val_dice,
                    "config": config,
                },
                checkpoint_path,
            )

            print(f"Best 3D model saved to: {checkpoint_path}")