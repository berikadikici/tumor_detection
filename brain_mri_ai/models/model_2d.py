import timm
import torch
import torch.nn as nn


class TumorDetectionModel2D(nn.Module):
    def __init__(
        self,
        model_name: str = "efficientnet_b3",
        num_classes: int = 2,
        pretrained: bool = True,
        in_channels: int = 3,
    ):
        super().__init__()

        self.model = timm.create_model(
            model_name,
            pretrained=pretrained,
            num_classes=num_classes,
            in_chans=in_channels,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.model(x)