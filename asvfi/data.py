"""Read clip manifests and align visual and audio inputs on a shared timeline."""

import csv
import json
import re
from pathlib import Path

import torch
import torchaudio
from PIL import Image
from torch.utils.data import Dataset
from torchaudio.prototype.pipelines import VGGISH
from torchvision.transforms import functional as transforms

STEPS = 17
FRAME_KEYS = ("I0", "GT", "I1")


def _resolve(row, root):
    for key in (*FRAME_KEYS, "A"):
        if not row.get(key):
            raise ValueError(f"Missing {key} in {row}")
        row[key] = root / row[key]
    # Legacy UCF manifests encode category and clip ID in the frame directory.
    directory = row["I0"].parent
    row.setdefault("clip_id", directory.name)
    row.setdefault("category", directory.parent.name)
    if not re.fullmatch(r"[\w-][\w.-]*", row["clip_id"]):
        raise ValueError(f"Invalid clip ID: {row['clip_id']}")
    return row


def read_sample(path):
    path = Path(path)
    row = _resolve(json.loads(path.read_text()), path.parent)
    row["split"] = "test"
    return row


def read_manifest(path):
    path = Path(path)
    with path.open(newline="") as file:
        rows = [_resolve(row, path.parent) for row in csv.DictReader(file)]
    seen = set()
    groups = {}
    for row in rows:
        clip = row["clip_id"]
        if clip.casefold() in seen:
            raise ValueError(f"Duplicate clip ID: {clip}")
        seen.add(clip.casefold())
        split = row.get("split")
        if split not in ("train", "validation", "test"):
            raise ValueError(f"Invalid split for {clip}: {split}")
        group = re.sub(r"(_g\d+)_c\d+$", r"\1", clip)
        if groups.setdefault(group, split) != split:
            raise ValueError(
                f"Source group {group} crosses splits. Regenerate the manifest."
            )
    return rows


def load_frames(row, augment=False):
    """Return first, target and last as aligned RGB byte tensors."""
    frames = []
    for key in FRAME_KEYS:
        with Image.open(row[key]) as image:
            frames.append(transforms.pil_to_tensor(image.convert("RGB")))
    if len({frame.shape for frame in frames}) != 1:
        raise ValueError(f"Mismatched frame sizes in {row['clip_id']}")
    frames = transforms.center_crop(torch.stack(frames), [224, 224])
    if augment:
        for axis in (-2, -1):
            if torch.rand(()) < 0.5:
                frames = frames.flip(axis)
    return frames


def video_features(first, last):
    """Expand endpoints into a C × T × H × W linear blend volume."""
    weights = torch.linspace(0, 1, STEPS)[None, :, None, None]
    return torch.lerp(first[:, None] / 255, last[:, None] / 255, weights)


def audio_features(path):
    """Center one VGGish log-mel patch at each of the STEPS video times."""
    waveform, rate = torchaudio.load(path)
    waveform = torchaudio.functional.resample(
        waveform.mean(0), rate, VGGISH.sample_rate
    )
    if waveform.numel() == 0:
        raise ValueError(f"Empty audio: {path}")
    # Each patch spans 96 windows of 25 ms, with a 10 ms hop.
    width = round((0.025 + 95 * 0.010) * VGGISH.sample_rate)
    centers = torch.linspace(0, waveform.numel() - 1, STEPS).round().long()
    padded = torch.nn.functional.pad(waveform, (width // 2, width // 2))
    extract = VGGISH.get_input_processor()
    return torch.cat([extract(padded[i : i + width]) for i in centers])


class ClipDataset(Dataset):
    def __init__(self, manifest, split):
        self.rows = [row for row in read_manifest(manifest) if row["split"] == split]
        self.augment = split == "train"

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        row = self.rows[index]
        first, target, last = load_frames(row, augment=self.augment)
        return video_features(first, last), audio_features(row["A"]), target / 255
