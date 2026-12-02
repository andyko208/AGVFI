"""Save aligned inputs and one predicted midpoint per clip."""

import argparse
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory

import torch
from torchvision.transforms.functional import to_pil_image

from .data import (
    audio_features,
    load_frames,
    read_manifest,
    read_sample,
    video_features,
)


@torch.inference_mode()
def predict(row, output, model=None, method="blend", device="cpu", mp4=False):
    first, target, last = load_frames(row)
    blend = ((first.float() + last) / 2).round().byte()
    images = {"first": first, "last": last, "target": target, "blend": blend}
    if model is not None:
        video = video_features(first, last)
        audio = audio_features(row["A"])
        if method == "video-only":
            audio = torch.zeros_like(audio)
        frame = model(video[None].to(device), audio[None].to(device))[0][0].cpu()
        if frame.shape != target.shape or not torch.isfinite(frame).all():
            raise ValueError(f"Invalid midpoint prediction for {row['clip_id']}")
        images[method] = (frame.clamp(0, 1) * 255).round().byte()

    directory = output / row["clip_id"]
    directory.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=directory) as temporary:
        stage = Path(temporary)
        for name, tensor in images.items():
            to_pil_image(tensor).save(stage / f"{name}.png")
        for name in ("first", "last", "target"):
            path = directory / f"{name}.png"
            if path.exists() and path.read_bytes() != (stage / path.name).read_bytes():
                raise ValueError(
                    f"Inputs changed for {row['clip_id']}. Use a fresh output directory."
                )
        if mp4:
            frames = b"".join(
                (stage / f"{name}.png").read_bytes()
                for name in ("first", method, "last")
            )
            subprocess.run(
                [
                    "ffmpeg",
                    "-loglevel",
                    "error",
                    "-f",
                    "image2pipe",
                    "-framerate",
                    "2",
                    "-i",
                    "-",
                    "-pix_fmt",
                    "yuv420p",
                    str(stage / f"{method}.mp4"),
                ],
                input=frames,
                check=True,
            )
        for path in stage.iterdir():
            path.replace(directory / path.name)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--sample", type=Path)
    source.add_argument(
        "--manifest", type=Path, default=Path("../data/UCF-101_split.csv")
    )
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument(
        "--blend", action="store_true", help="Average the endpoints without a model"
    )
    mode.add_argument("--checkpoint", type=Path)
    parser.add_argument("--output", type=Path, default=Path("runs/benchmark"))
    parser.add_argument(
        "--device", default="cuda" if torch.cuda.is_available() else "cpu"
    )
    parser.add_argument(
        "--mp4", action="store_true", help="Export a three-frame preview using FFmpeg"
    )
    parser.add_argument("--scale", "-s", type=int, choices=[2], default=2)
    parser.add_argument("--optimizer", choices=["adam", "adamw"], default="adamw")
    parser.add_argument("--lr", type=float, default=6e-4)
    args = parser.parse_args()

    if args.sample:
        rows = [read_sample(args.sample)]
    else:
        rows = [r for r in read_manifest(args.manifest) if r["split"] == "test"]
    if not rows:
        parser.error("The manifest has no test clips")

    model, method = None, "blend"
    if not args.blend:
        from .model import load_model

        checkpoint = args.checkpoint or Path(
            f"weights/asvfi/{args.optimizer}_{args.lr}.pth"
        )
        manifest = None if args.sample else args.manifest
        model, method = load_model(checkpoint, args.device, manifest=manifest)
        if method not in ("audio-guided", "video-only"):
            parser.error(f"Unknown checkpoint method: {method}")
    for row in rows:
        predict(row, args.output, model, method, args.device, args.mp4)
    print(f"Saved {len(rows)} {method} midpoint(s) in {args.output}")


if __name__ == "__main__":
    main()
