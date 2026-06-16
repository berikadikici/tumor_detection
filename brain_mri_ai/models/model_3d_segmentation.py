import torch
import torch.nn as nn
from monai.networks.nets import UNet


class TumorSegmentationModel3D(nn.Module):
    def __init__(
        self,
        in_channels: int = 4,
        out_channels: int = 4,
        channels=(16, 32, 64, 128, 256),
        strides=(2, 2, 2, 2),
        num_res_units: int = 2,
    ):
        super().__init__()

        self.model = UNet(
            spatial_dims=3,
            in_channels=in_channels,
            out_channels=out_channels,
            channels=channels,
            strides=strides,
            num_res_units=num_res_units,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.model(x)