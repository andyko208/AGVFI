"""Build a grouped manifest from UCF-101 triplets or raw videos with audio."""

import argparse
import csv
import json
import random
import re
import subprocess
from collections import Counter
from fractions import Fraction
from pathlib import Path
from tempfile import TemporaryDirectory


def split_groups(clip_ids, seed):
    groups = {}
    for clip in clip_ids:
        match = re.fullmatch(r"(v_.+_g\d+)_c\d+", clip)
        if not match or clip in groups:
            raise ValueError(f"Invalid or duplicate UCF clip ID: {clip}")
        groups[clip] = match[1]
    sources = sorted(set(groups.values()))
    if len(sources) < 3:
        raise ValueError(
            "Need at least three source groups for train, validation and test"
        )
    random.Random(seed).shuffle(sources)
    count = max(1, round(len(sources) * 0.1))
    splits = dict.fromkeys(sources, "train")
    splits.update(dict.fromkeys(sources[:count], "test"))
    splits.update(dict.fromkeys(sources[count : 2 * count], "validation"))
    return {clip: splits[group] for clip, group in groups.items()}


def extract(video, image_dir, audio_dir):
    """Keep three equally spaced frames and the soundtrack between endpoints."""
    metadata = subprocess.check_output(
        [
            "ffprobe",
            "-v",
            "error",
            "-show_streams",
            "-of",
            "json",
            str(video),
        ]
    )
    streams = json.loads(metadata)["streams"]
    if not any(stream["codec_type"] == "audio" for stream in streams):
        raise ValueError("No audio track")
    stream = next((s for s in streams if s["codec_type"] == "video"), None)
    if stream is None:
        raise ValueError("No video track")
    count = int(stream["nb_frames"])
    if count < 3:
        raise ValueError("Fewer than three frames")
    middle = (count - 1) // 2
    indices = (0, middle, 2 * middle)
    duration = float(indices[-1] / Fraction(stream["avg_frame_rate"]))
    select = "+".join(f"eq(n,{i})" for i in indices)
    with TemporaryDirectory(dir=video.parents[2]) as temporary:
        stage = Path(temporary)
        subprocess.run(
            [
                "ffmpeg",
                "-loglevel",
                "error",
                "-i",
                str(video),
                "-map",
                "0:v:0",
                "-vf",
                f"select='{select}'",
                "-vsync",
                "0",
                str(stage / "%d.png"),
                "-map",
                "0:a:0",
                "-af",
                "aresample=async=1:first_pts=0,apad",
                "-t",
                str(duration),
                "-ac",
                "1",
                "-ar",
                "16000",
                str(stage / "0001.wav"),
            ],
            check=True,
        )
        if not (stage / "3.png").exists():
            raise ValueError("Could not decode all three frames")
        image_dir.mkdir(parents=True, exist_ok=True)
        audio_dir.mkdir(parents=True, exist_ok=True)
        for i, frame in enumerate(indices, 1):
            (stage / f"{i}.png").replace(image_dir / f"{frame + 1:04d}.png")
        (stage / "0001.wav").replace(audio_dir / "0001.wav")


def prepare(root, seed, from_raw):
    source = root / ("UCF-101" if from_raw else "UCF-101_imgs")
    candidates = sorted(source.glob("*/*.avi" if from_raw else "*/*"))
    rows = []
    failures = []
    for path in candidates:
        if not from_raw and not path.is_dir():
            continue
        category, clip = path.parent.name, path.stem
        images = root / "UCF-101_imgs" / category / clip
        audio = root / "UCF-101_wavs" / category / clip
        try:
            if from_raw and not images.exists() and not audio.exists():
                extract(path, images, audio)
            frames = sorted(images.glob("*.png"), key=lambda p: int(p.stem))
            wavs = list(audio.glob("*.wav"))
            if len(frames) != 3 or len(wavs) != 1:
                raise ValueError("Expected three numbered PNGs and one WAV")
            first, middle, last = (int(frame.stem) for frame in frames)
            if middle - first != last - middle or first == last:
                raise ValueError("Frames are not equally spaced")
        except (
            ValueError,
            KeyError,
            ZeroDivisionError,
            subprocess.CalledProcessError,
        ) as error:
            failures.append((clip, str(error)))
            continue
        row = {"clip_id": clip, "category": category}
        for key, file in zip(("I0", "GT", "I1", "A"), frames + wavs):
            row[key] = file.relative_to(root).as_posix()
        rows.append(row)
    with (root / "excluded.csv").open("w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["clip_id", "reason"])
        writer.writerows(failures)
    splits = split_groups([row["clip_id"] for row in rows], seed)
    manifest = root / "UCF-101_split.csv"
    with TemporaryDirectory(dir=root) as temporary:
        staged = Path(temporary) / manifest.name
        with staged.open("w", newline="") as file:
            writer = csv.DictWriter(
                file, ["clip_id", "category", "split", "I0", "GT", "I1", "A"]
            )
            writer.writeheader()
            for row in rows:
                writer.writerow(dict(row, split=splits[row["clip_id"]]))
        staged.replace(manifest)
    print(f"{manifest}: {dict(Counter(splits.values()))}, excluded {len(failures)}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--extract", action="store_true", help="Extract missing clips using FFmpeg"
    )
    args = parser.parse_args()
    prepare(args.root, args.seed, args.extract)
