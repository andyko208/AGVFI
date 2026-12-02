import csv

import pytest
from PIL import Image

from asvfi.evaluate import evaluate
from scripts.make_figures import make_figures


def save_clip(folder, guided):
    folder.mkdir()
    for name, color in {
        "target": "white",
        "first": "black",
        "last": "white",
        "blend": "gray",
        "video-only": "gray",
        "audio-guided": guided,
    }.items():
        Image.new("RGB", (224, 224), color).save(folder / f"{name}.png")


def test_paired_scores_and_figures(tmp_path, capsys):
    records = [
        {
            "clip_id": clip,
            "category": "a",
            "split": "test",
            "I0": tmp_path / "z/first.png",
            "I1": tmp_path / "z/last.png",
            "GT": tmp_path / "z/target.png",
        }
        for clip in ("z", "broken", "m", "missing", "a", "stale")
    ]
    records.append({"clip_id": "training", "category": "a", "split": "train"})
    for clip, color in [
        ("z", "white"),
        ("broken", "black"),
        ("m", "gray"),
        ("a", "black"),
    ]:
        save_clip(tmp_path / clip, color)
    Image.new("RGB", (23, 24)).save(tmp_path / "broken/audio-guided.png")
    save_clip(tmp_path / "stale", "white")
    Image.new("RGB", (224, 224), "red").save(tmp_path / "stale/target.png")

    evaluate(records, tmp_path, tmp_path)
    with (tmp_path / "per_clip.csv").open() as file:
        rows = list(csv.DictReader(file))
    scores = {(row["clip_id"], row["method"]): row for row in rows}
    assert len(scores) == len(rows) == 9
    assert float(scores["z", "audio-guided"]["psnr"]) == 80
    assert float(scores["z", "audio-guided"]["ssim"]) == pytest.approx(1)
    assert float(scores["a", "audio-guided"]["psnr"]) == 0
    with (tmp_path / "excluded.csv").open() as file:
        skipped = list(csv.DictReader(file))
    assert {row["clip_id"] for row in skipped} == {"broken", "missing", "stale"}
    assert all(row["reason"] for row in skipped)
    assert "3 of 6" in capsys.readouterr().out

    selected = make_figures(tmp_path / "per_clip.csv", tmp_path, tmp_path)
    assert selected == {"midpoint-comparison": "m", "failure-case": "a"}
    for name in selected:
        assert (tmp_path / f"{name}.png").exists()


def test_duplicate_methods_rejected(tmp_path):
    with pytest.raises(ValueError, match="unique"):
        evaluate([], tmp_path, tmp_path, ["blend", "blend"])
