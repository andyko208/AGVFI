"""Show the median and weakest change in midpoint SSIM from adding audio."""

import argparse
import csv
import math
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont


def select_clips(scores):
    clips = {}
    with scores.open(newline="") as file:
        for row in csv.DictReader(file):
            clip_id = row["clip_id"]
            if not clip_id or Path(clip_id).name != clip_id or clip_id == "..":
                raise ValueError(f"Invalid clip ID: {clip_id}")
            methods = clips.setdefault(clip_id, {})
            method = row["method"]
            value = float(row["ssim"])
            if method in methods or not math.isfinite(value):
                raise ValueError(f"Duplicate or invalid {method} score for {clip_id}")
            methods[method] = value

    if not clips:
        raise ValueError("The score table is empty")
    changes = []
    for clip_id, methods in clips.items():
        if "video-only" not in methods or "audio-guided" not in methods:
            raise ValueError(f"Both model scores are required for {clip_id}")
        changes.append((methods["audio-guided"] - methods["video-only"], clip_id))

    changes.sort()
    return {
        "midpoint-comparison": changes[len(changes) // 2][1],
        "failure-case": changes[0][1],
    }


def contact_sheet(folder):
    rows = [
        [("first", "First frame"), ("last", "Last frame")],
        [
            ("video-only", "Video only"),
            ("audio-guided", "With audio"),
            ("target", "Actual midpoint"),
        ],
    ]
    size, gap, label_height = 336, 16, 62
    width = 3 * size + 4 * gap
    height = 2 * (size + label_height) + 3 * gap
    sheet = Image.new("RGB", (width, height), "#f2f5f8")
    draw = ImageDraw.Draw(sheet)
    font = ImageFont.load_default(size=40)
    for index, row in enumerate(rows):
        x = (width - len(row) * size - (len(row) - 1) * gap) // 2
        y = gap + index * (size + gap + label_height)
        for filename, label in row:
            with Image.open(folder / f"{filename}.png") as image:
                if image.size != (224, 224):
                    raise ValueError(
                        f"Expected a 224 x 224 crop for {folder.name}/{filename}"
                    )
                sheet.paste(
                    image.resize((size, size), Image.Resampling.LANCZOS), (x, y)
                )
            draw.text(
                (x + size // 2, y + size + label_height // 2),
                label,
                fill="#15263d",
                font=font,
                anchor="mm",
            )
            x += size + gap
    return sheet


def make_figures(scores, predictions, output):
    selected = select_clips(scores)
    figures = {
        name: contact_sheet(predictions / clip_id) for name, clip_id in selected.items()
    }
    output.mkdir(parents=True, exist_ok=True)
    for name, figure in figures.items():
        figure.save(output / f"{name}.png")
        print(f"{name}.png — {selected[name]}")
    return selected


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scores", type=Path, required=True)
    parser.add_argument("--predictions", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    make_figures(args.scores, args.predictions, args.output)
