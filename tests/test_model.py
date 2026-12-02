from hashlib import sha256

import pytest
import torch
from torch import nn

from asvfi.model import ASVFI, AudioGuidedAttention, load_model
from asvfi.train import make_optimizer, save_best


def test_fusion_is_trained_and_survives_reload(tmp_path):
    # Exercise the full model on a short sequence and a small spatial crop.
    torch.manual_seed(3)
    model = ASVFI(time_steps=2)
    video = torch.rand(1, 3, 2, 8, 8)
    audio = torch.rand(1, 2, 1, 96, 64)
    for name, weight in model.named_parameters():
        weight.requires_grad_(name.startswith("fusion_layers."))
    optimizer = make_optimizer(model, "adam", 1e-3, (0.9, 0.99))
    before = model.fusion_layers[-1].channel_gate.weight.detach().clone()
    (prediction,) = model(video, audio)
    assert prediction.shape == (1, 3, 8, 8)
    prediction.square().mean().backward()
    optimizer.step()
    assert not torch.equal(before, model.fusion_layers[-1].channel_gate.weight)
    assert all(
        f"fusion_layers.{stage}.channel_gate.weight" in model.state_dict()
        for stage in range(6)
    )

    manifest = tmp_path / "split.csv"
    manifest.write_text("original split")
    path = tmp_path / "best.pth"
    torch.save(
        {
            "method": "audio-guided",
            "time_steps": 2,
            "manifest_sha256": sha256(manifest.read_bytes()).hexdigest(),
            "model_state_dict": model.state_dict(),
        },
        path,
    )
    loaded, method = load_model(path, "cpu", manifest=manifest)
    assert method == "audio-guided"
    with torch.no_grad():
        torch.testing.assert_close(
            model.eval()(video, audio)[0], loaded(video, audio)[0]
        )
    manifest.write_text("different split")
    with pytest.raises(ValueError, match="manifest"):
        load_model(path, "cpu", manifest=manifest)
    del loaded
    path.unlink()


def test_spatial_attention_can_learn_distinct_locations():
    torch.manual_seed(4)
    attention = AudioGuidedAttention(8)
    video = torch.rand(1, 8, 2, 4, 4)
    audio = torch.rand(1, 2, 128)
    attention(video, audio).square().mean().backward()
    assert attention.spatial_score.weight.grad.abs().sum() > 0


def test_rejects_legacy_weights(tmp_path):
    path = tmp_path / "legacy.pth"
    torch.save({"model_state_dict": {}}, path)
    with pytest.raises(ValueError, match="retrain"):
        load_model(path, "cpu")


@pytest.mark.parametrize(
    "name, expected", [("adam", torch.optim.Adam), ("adamw", torch.optim.AdamW)]
)
def test_optimizer_matches_label(name, expected):
    assert type(make_optimizer(nn.Linear(2, 2), name, 1e-3, (0.9, 0.99))) is expected


def test_best_checkpoint_tracks_lowest_validation_loss(tmp_path):
    path = tmp_path / "best.pth"
    best = float("inf")
    for loss in [0.5, 0.1, 0.2]:
        best = save_best(path, {"validation_loss": loss}, best)
    assert torch.load(path, weights_only=True)["validation_loss"] == best == 0.1
