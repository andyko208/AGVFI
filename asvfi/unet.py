"""FLAVR-inspired 3D U-Net decoder for a single RGB midpoint."""

from torch import nn

from .resnet3d import FeatureGate


class DecoderStage(nn.Module):
    def __init__(self, inputs, outputs, stride, time_steps):
        super().__init__()
        self.upsample = nn.Sequential(
            nn.ConvTranspose3d(
                inputs,
                outputs,
                (3, stride + 2, stride + 2),
                stride=(1, stride, stride),
                padding=1,
            ),
            FeatureGate(outputs),
            nn.LeakyReLU(0.2, inplace=True),
        )
        channels = outputs * time_steps
        self.mix_time = nn.Conv2d(channels, channels, 3, padding=1)

    def forward(self, features):
        features = self.upsample(features)
        # Fold time into channels to mix neighboring pixels across all time steps.
        return self.mix_time(features.flatten(1, 2)).reshape_as(features)


class VideoDecoder(nn.Module):
    def __init__(self, time_steps):
        super().__init__()
        self.stages = nn.ModuleList(
            [
                DecoderStage(512, 256, 1, time_steps),
                DecoderStage(512, 128, 2, time_steps),
                DecoderStage(256, 64, 2, time_steps),
                DecoderStage(128, 64, 1, time_steps),
                DecoderStage(128, 64, 2, time_steps),
            ]
        )
        self.to_rgb = nn.Sequential(
            nn.Conv2d(time_steps * 64, 64, 1, bias=False),
            nn.LeakyReLU(0.2, inplace=True),
            nn.ReflectionPad2d(3),
            nn.Conv2d(64, 3, 7),
        )

    def forward(self, features):
        # Group the full set of channels for each time step.
        return self.to_rgb(features.transpose(1, 2).flatten(1, 2))
