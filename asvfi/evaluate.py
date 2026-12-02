"""Score withheld midpoints on the same test clips for every selected method."""

import argparse
import csv
from pathlib import Path
from statistics import mean

import torch
from PIL import Image
from pytorch_msssim import ssim
from torchvision.transforms.functional import pil_to_tensor

from .data import load_frames, read_manifest, read_sample

METHODS = ("blend", "video-only", "audio-guided")


def read_image(path):
    with Image.open(path) as image:
        return pil_to_tensor(image.convert("RGB"))


def midpoint_scores(prediction, target):
    """RGB PSNR in dB (capped at 80) and single-scale SSIM."""
    if prediction.shape != target.shape:
        raise ValueError("Prediction and midpoint dimensions differ")
    prediction = prediction.unsqueeze(0).float() / 255
    target = target.unsqueeze(0).float() / 255
    mse = (prediction - target).square().mean()
    return {
        "psnr": (-10 * torch.log10(mse.clamp_min(1e-8))).item(),
        "ssim": ssim(prediction, target, data_range=1.0).item(),
    }


def score_clip(clip, folder, methods):
    first, target, last = load_frames(clip)
    for name, expected in (("first", first), ("target", target), ("last", last)):
        if not torch.equal(read_image(folder / f"{name}.png"), expected):
            raise ValueError(f"Saved {name} differs from the source crop")

    rows = []
    for method in methods:
        prediction = read_image(folder / f"{method}.png")
        if method == "blend":
            blend = ((first.float() + last) / 2).round().byte()
            if not torch.equal(prediction, blend):
                raise ValueError("Blend differs from the endpoint average")
        rows.append(
            {
                "clip_id": clip["clip_id"],
                "category": clip["category"],
                "method": method,
                **midpoint_scores(prediction, target),
            }
        )
    return rows


def write_csv(path, columns, rows):
    with path.open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)


def print_summary(rows, methods):
    print("| Method | Clips | PSNR (dB) ↑ | SSIM ↑ |")
    print("| --- | ---: | ---: | ---: |")
    averages = {}
    for method in methods:
        scores = [row for row in rows if row["method"] == method]
        psnr_mean = mean(row["psnr"] for row in scores)
        ssim_mean = mean(row["ssim"] for row in scores)
        averages[method] = (psnr_mean, ssim_mean)
        print(f"| {method} | {len(scores)} | {psnr_mean:.3f} | {ssim_mean:.5f} |")

    if "video-only" in averages and "audio-guided" in averages:
        audio_psnr, audio_ssim = averages["audio-guided"]
        video_psnr, video_ssim = averages["video-only"]
        print(
            f"\nAdding audio changed PSNR by {audio_psnr - video_psnr:+.3f} dB and SSIM by "
            f"{audio_ssim - video_ssim:+.5f}."
        )


def evaluate(records, predictions, output, methods=METHODS):
    if not methods or len(methods) != len(set(methods)):
        raise ValueError("Choose one or more unique methods")

    rows = []
    excluded = []
    for clip in records:
        if clip["split"] != "test":
            continue
        clip_id = clip["clip_id"]
        try:
            rows.extend(score_clip(clip, predictions / clip_id, methods))
        except (OSError, ValueError) as error:
            excluded.append({"clip_id": clip_id, "reason": str(error)})

    output.mkdir(parents=True, exist_ok=True)
    write_csv(output / "excluded.csv", ["clip_id", "reason"], excluded)
    write_csv(
        output / "per_clip.csv", ["clip_id", "category", "method", "psnr", "ssim"], rows
    )
    count = len(rows) // len(methods)
    print(
        f"Scored {count} of {count + len(excluded)} clips. See {output / 'excluded.csv'} for exclusions."
    )
    if not rows:
        raise ValueError(
            "No complete test clips. Check the manifest and prediction directory."
        )
    print_summary(rows, methods)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group()
    source.add_argument(
        "--manifest", type=Path, default=Path("../data/UCF-101_split.csv")
    )
    source.add_argument("--sample", type=Path)
    parser.add_argument("--predictions", type=Path, default=Path("runs/benchmark"))
    parser.add_argument("--output", type=Path, default=Path("runs/scores"))
    parser.add_argument(
        "--methods", nargs="+", choices=(*METHODS, "pervfi"), default=METHODS
    )
    parser.add_argument("--scale", "-s", type=int, choices=[2], help=argparse.SUPPRESS)
    parser.add_argument("--optimizer", help=argparse.SUPPRESS)
    parser.add_argument("--lr", type=float, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.optimizer or args.lr is not None:
        print(
            f"Reading saved predictions from {args.predictions}. Select the run with --predictions."
        )
    records = (
        [read_sample(args.sample)] if args.sample else read_manifest(args.manifest)
    )
    evaluate(records, args.predictions, args.output, args.methods)


if __name__ == "__main__":
    main()
