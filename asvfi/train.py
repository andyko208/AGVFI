"""Train the audio-guided model or its matched video-only control."""

import argparse
import math
import random
from hashlib import sha256
from pathlib import Path
from tempfile import NamedTemporaryFile

import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader

from .data import ClipDataset
from .model import ASVFI, load_model


def make_optimizer(model, name, lr, betas):
    optimizer = {"adam": torch.optim.Adam, "adamw": torch.optim.AdamW}[name]
    return optimizer(model.parameters(), lr=lr, betas=betas)


def save_checkpoint(path, checkpoint):
    # Keep the previous complete file usable if serialization fails.
    with NamedTemporaryFile(dir=path.parent, delete=False) as file:
        temporary = Path(file.name)
    try:
        torch.save(checkpoint, temporary)
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def save_best(path, checkpoint, best_loss):
    if checkpoint["validation_loss"] < best_loss:
        save_checkpoint(path, checkpoint)
        return checkpoint["validation_loss"]
    return best_loss


def run_epoch(model, loader, device, method, optimizer=None):
    training = optimizer is not None
    model.train(training)
    total_loss = 0.0
    with torch.set_grad_enabled(training):
        for video, audio, target in loader:
            if training:
                optimizer.zero_grad(set_to_none=True)
            if method == "video-only":
                audio = torch.zeros_like(audio)
            (prediction,) = model(video.to(device), audio.to(device))
            loss = F.l1_loss(prediction, target.to(device))
            if not torch.isfinite(loss):
                raise ValueError(
                    "Non-finite frame loss. Check the data and learning rate."
                )
            if training:
                loss.backward()
                optimizer.step()
            total_loss += loss.item()
    return total_loss / len(loader)


def train(args):
    torch.manual_seed(args.seed)
    random.seed(args.seed)
    training = ClipDataset(args.manifest, "train")
    validation = ClipDataset(args.manifest, "validation")
    if not len(training) or not len(validation):
        raise ValueError(
            "Create a manifest with train and validation splits before training"
        )
    train_loader = DataLoader(training, batch_size=1, shuffle=True)
    val_loader = DataLoader(validation, batch_size=1)

    path = args.checkpoint
    path.parent.mkdir(parents=True, exist_ok=True)
    latest = path.with_suffix(".last.pth")
    settings = {
        "manifest_sha256": sha256(args.manifest.read_bytes()).hexdigest(),
        "method": args.method,
        "optimizer": args.optimizer,
        "lr": args.lr,
        "betas": (args.beta1, args.beta2),
        "loss": "L1",
        "seed": args.seed,
        "pretrained_audio": not args.random_audio,
    }

    start = args.start_epoch
    best = math.inf
    if args.resume:
        state = torch.load(latest, map_location="cpu", weights_only=True, mmap=True)
        if any(state[key] != value for key, value in settings.items()):
            raise ValueError("Training settings differ from the saved run")
        model, _ = load_model(latest, args.device, manifest=args.manifest)
        start = state["epoch"]
        best = torch.load(path, map_location="cpu", weights_only=True, mmap=True)[
            "validation_loss"
        ]
    else:
        if path.exists() or latest.exists():
            raise FileExistsError("Choose another --checkpoint path or use --resume")
        model = ASVFI(pretrained_audio=settings["pretrained_audio"]).to(args.device)

    optimizer = make_optimizer(model, args.optimizer, args.lr, settings["betas"])
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, patience=1)
    if args.resume:
        optimizer.load_state_dict(state["optimizer_state_dict"])
        scheduler.load_state_dict(state["scheduler_state_dict"])
        torch.set_rng_state(state["torch_rng"])
        random.setstate(state["python_rng"])
        del state

    for epoch in range(start + 1, start + args.epochs + 1):
        train_loss = run_epoch(model, train_loader, args.device, args.method, optimizer)
        val_loss = run_epoch(model, val_loader, args.device, args.method)
        scheduler.step(val_loss)
        checkpoint = {
            **settings,
            "epoch": epoch,
            "time_steps": model.time_steps,
            "model_state_dict": model.state_dict(),
            "validation_loss": val_loss,
        }
        best = save_best(path, checkpoint, best)
        checkpoint.update(
            optimizer_state_dict=optimizer.state_dict(),
            scheduler_state_dict=scheduler.state_dict(),
            torch_rng=torch.get_rng_state(),
            python_rng=random.getstate(),
        )
        save_checkpoint(latest, checkpoint)
        print(
            f"Epoch {epoch} | train L1 {train_loss:.5f} | validation L1 {val_loss:.5f}"
        )
    print(f"Best validation L1 {best:.5f} | {path}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--manifest", type=Path, default=Path("../data/UCF-101_split.csv")
    )
    parser.add_argument(
        "--checkpoint", type=Path, help="Path for the best validation model"
    )
    parser.add_argument(
        "--method", choices=("audio-guided", "video-only"), default="audio-guided"
    )
    parser.add_argument(
        "--epochs", type=int, default=1, help="Additional epochs to run"
    )
    parser.add_argument(
        "--resume", action="store_true", help="Continue from the last complete epoch"
    )
    parser.add_argument(
        "--start_epoch", type=int, default=0, help="Initial epoch label"
    )
    parser.add_argument("--seed", "--random_seed", type=int, default=12345)
    parser.add_argument("--optimizer", choices=("adam", "adamw"), default="adamw")
    parser.add_argument("--lr", type=float, default=6e-4)
    parser.add_argument("--beta1", type=float, default=0.9)
    parser.add_argument("--beta2", type=float, default=0.99)
    parser.add_argument("--loss", choices=("1*L1",), default="1*L1")
    parser.add_argument(
        "--random-audio", action="store_true", help="Initialize VGGish offline"
    )
    parser.add_argument(
        "--device", default="cuda" if torch.cuda.is_available() else "cpu"
    )
    args = parser.parse_args()
    if args.epochs < 1 or args.start_epoch < 0:
        parser.error("--epochs must be positive and --start_epoch must be nonnegative")
    if args.checkpoint is None:
        prefix = "video-only_" if args.method == "video-only" else ""
        args.checkpoint = Path(f"weights/asvfi/{prefix}{args.optimizer}_{args.lr}.pth")
    train(args)


if __name__ == "__main__":
    main()
