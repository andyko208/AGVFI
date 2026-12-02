"""Predict a withheld video frame using sound and two endpoint images."""

from hashlib import sha256
from pathlib import Path

import torch
from torch import nn
from torchaudio.prototype.pipelines import VGGISH

from .data import STEPS
from .resnet3d import VideoEncoder
from .unet import VideoDecoder


class AudioGuidedAttention(nn.Module):
    """Use a VGGish embedding to weight channels, then spatial locations.

    Adapted from https://github.com/FloretCat/CMRAN/blob/master/model/models.py
    """

    def __init__(self, channels):
        super().__init__()
        self.channel_audio = nn.Linear(128, channels)
        self.channel_video = nn.Linear(channels, channels)
        self.channel_hidden = nn.Linear(channels, 256)
        self.channel_gate = nn.Linear(256, channels)

        self.spatial_audio = nn.Linear(128, 256)
        self.spatial_video = nn.Linear(channels, 256)
        self.spatial_score = nn.Linear(256, 1)

    def forward(self, video, audio):
        # Group pixels by time step: (batch, time, height * width, channels).
        height, width = video.shape[-2:]
        pixels = video.permute(0, 2, 3, 4, 1).flatten(2, 3)
        context = self.channel_video(pixels).relu_().mean(dim=2)
        context = context * self.channel_audio(audio).relu()
        gate = self.channel_gate(self.channel_hidden(context).relu()).sigmoid()
        pixels = pixels * (1 + gate.unsqueeze(2))

        visual = self.spatial_video(pixels).relu_()
        sound = self.spatial_audio(audio).relu().unsqueeze(2)
        scores = self.spatial_score(visual * sound).tanh()
        # Normalize across pixels. Unit mean keeps the scale stable across resolutions.
        weights = scores.softmax(dim=2) * (height * width)
        attended = (pixels * weights).unflatten(2, (height, width))
        return attended.permute(0, 4, 1, 2, 3)


class ASVFI(nn.Module):
    """Fuse time-aligned audio with video at six decoder stages."""

    def __init__(self, time_steps=STEPS, pretrained_audio=False):
        super().__init__()
        self.time_steps = time_steps
        self.audio_encoder = VGGISH.get_model() if pretrained_audio else VGGISH.VGGish()
        self.video_encoder = VideoEncoder()
        self.video_decoder = VideoDecoder(time_steps)
        self.fusion_layers = nn.ModuleList(
            AudioGuidedAttention(channels) for channels in (512, 512, 256, 128, 128, 64)
        )

    def forward(self, video, audio):
        """Accept (B, 3, T, H, W) video and (B, T, 1, 96, 64) log-mel patches."""
        if video.size(2) != self.time_steps or audio.size(1) != self.time_steps:
            raise ValueError(
                f"Audio and video must each have {self.time_steps} time steps"
            )
        # Per-channel mean centering follows https://github.com/myungsub/CAIN.
        mean = video.mean(dim=(2, 3, 4), keepdim=True)
        scales = self.video_encoder(video - mean)
        sound = self.audio_encoder(audio.flatten(0, 1)).unflatten(0, audio.shape[:2])

        features = scales.pop()
        for index, stage in enumerate(self.video_decoder.stages):
            features = stage(self.fusion_layers[index](features, sound))
            if scales:
                features = torch.cat((scales.pop(), features), dim=1)

        features = self.fusion_layers[-1](features, sound)
        return [self.video_decoder(features) + mean.squeeze(2)]


def load_model(checkpoint_path, device, manifest=None):
    """Load a complete prediction checkpoint offline and check its test split."""
    checkpoint = torch.load(
        checkpoint_path, map_location="cpu", weights_only=True, mmap=True
    )
    state = checkpoint["model_state_dict"]
    if not any(name.startswith("fusion_layers.") for name in state):
        raise ValueError(
            "Legacy checkpoint lacks fusion weights. Please retrain the model."
        )
    if checkpoint.get("method") not in ("audio-guided", "video-only"):
        raise ValueError("Expected an audio-guided or video-only checkpoint")
    if manifest is not None:
        digest = sha256(Path(manifest).read_bytes()).hexdigest()
        if digest != checkpoint["manifest_sha256"]:
            raise ValueError(
                "The prediction manifest differs from the training manifest"
            )
    # Allocate storage from the checkpoint only once, including VGGish weights.
    with torch.device("meta"):
        model = ASVFI(time_steps=checkpoint["time_steps"])
    model.load_state_dict(state, strict=True, assign=True)
    return model.to(device).eval(), checkpoint["method"]
