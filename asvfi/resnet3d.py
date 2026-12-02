"""Time-preserving ResNet blocks adapted from TorchVision.

https://github.com/pytorch/vision/tree/main/torchvision/models/video
"""

from torch import nn


class FeatureGate(nn.Module):
    """Reweight channels using the mean over space and time."""

    def __init__(self, channels):
        super().__init__()
        self.gate = nn.Sequential(
            nn.AdaptiveAvgPool3d(1),
            nn.Conv3d(channels, channels, 1),
            nn.Sigmoid(),
        )

    def forward(self, features):
        return features * self.gate(features)


class ResidualBlock(nn.Module):
    def __init__(self, inputs, outputs, stride):
        super().__init__()
        stride = (1, stride, stride)
        self.layers = nn.Sequential(
            nn.Conv3d(inputs, outputs, 3, stride=stride, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv3d(outputs, outputs, 3, padding=1),
            FeatureGate(outputs),
        )
        self.skip = (
            nn.Identity()
            if inputs == outputs and stride == (1, 1, 1)
            else nn.Conv3d(inputs, outputs, 1, stride=stride, bias=False)
        )

    def forward(self, features):
        return (self.layers(features) + self.skip(features)).relu()


def stage(inputs, outputs, stride=1):
    return nn.Sequential(
        ResidualBlock(inputs, outputs, stride),
        ResidualBlock(outputs, outputs, 1),
    )


class VideoEncoder(nn.Module):
    """Return five levels of visual features, retaining every time step."""

    def __init__(self):
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv3d(3, 64, (3, 7, 7), stride=(1, 2, 2), padding=(1, 3, 3)),
            nn.ReLU(),
        )
        self.stages = nn.ModuleList(
            [
                stage(64, 64),
                stage(64, 64),
                stage(64, 128, stride=2),
                stage(128, 256, stride=2),
                stage(256, 512),
            ]
        )
        for layer in self.modules():
            if isinstance(layer, nn.Conv3d):
                nn.init.kaiming_normal_(
                    layer.weight, mode="fan_out", nonlinearity="relu"
                )
                if layer.bias is not None:
                    nn.init.zeros_(layer.bias)

    def forward(self, video):
        features = self.stem(video)
        scales = []
        for block in self.stages:
            features = block(features)
            scales.append(features)
        return scales
