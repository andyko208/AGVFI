import csv

import pytest
import torch
import torchaudio
from PIL import Image

from asvfi.data import ClipDataset, audio_features, load_frames, read_manifest
from asvfi.predict import predict
from scripts.prepare_data import split_groups


def test_grouped_split():
    ids = [f"v_Action_g{group:02}_c{clip:02}" for group in range(10) for clip in (1, 2)]
    splits = split_groups(ids, seed=42)
    assert split_groups(ids[::-1], seed=42) == splits
    assert set(splits.values()) == {"train", "validation", "test"}
    assert len(splits) == len(ids)
    for first, second in zip(ids[::2], ids[1::2]):
        assert splits[first] == splits[second]


def test_resampling_preserves_midpoint(tmp_path):
    audio = torch.zeros(1, 8000 * 6)
    audio[0, 8000 * 3] = 0.9
    wav = tmp_path / "click.wav"
    torchaudio.save(wav, audio, 8000)
    features = audio_features(wav)
    assert features.shape == (17, 1, 96, 64)
    energy = (features[8] - features[0]).abs().sum(dim=(0, 2))
    assert energy.max() > 0
    assert abs(energy.argmax() - 48) <= 1


def test_triplet_geometry_in_training_and_prediction(tmp_path):
    image = Image.new("RGB", (300, 240))
    image.putpixel((40, 40), (255, 0, 0))
    for name in ("first", "middle", "last"):
        image.save(tmp_path / f"{name}.png")
    torchaudio.save(tmp_path / "sound.wav", torch.zeros(1, 8000), 8000)
    manifest = tmp_path / "clips.csv"
    manifest.write_text(
        "clip_id,category,split,I0,I1,A,GT\n"
        "one,motion,test,first.png,last.png,sound.wav,middle.png\n"
    )
    row = read_manifest(manifest)[0]
    for _ in range(8):
        first, middle, last = load_frames(row, augment=True)
        assert torch.equal(first, middle) and torch.equal(middle, last)
    video, _, target = ClipDataset(manifest, "test")[0]
    assert video.shape == (3, 17, 224, 224)
    assert torch.equal(video[:, 0], target)
    assert target[0, 32, 2] == 1
    predict(row, tmp_path / "output")
    with Image.open(tmp_path / "output/one/blend.png") as blend:
        assert blend.getpixel((2, 32)) == (255, 0, 0)


def test_manifest_rejects_group_leakage(tmp_path):
    path = tmp_path / "clips.csv"
    with path.open("w") as file:
        writer = csv.writer(file)
        writer.writerow(["clip_id", "category", "split", "I0", "I1", "GT", "A"])
        for index, split in enumerate(("train", "test")):
            writer.writerow(
                [f"v_Motion_g01_c0{index}", "Motion", split, "a", "b", "c", "d"]
            )
    with pytest.raises(ValueError, match="group"):
        read_manifest(path)
