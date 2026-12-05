"""Train DB-FAT from an existing HDF5 channel file (no channel generator included)."""
from __future__ import annotations

import argparse
from pathlib import Path
import h5py
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset
from torch.amp import GradScaler, autocast

from models.fractal_dit import FractalDiT
from selection import initial_probe_mask, make_training_mask
from utils.config import Config


def nmse_loss(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    axes = (2, 3, 4, 5)
    error = (pred - target).square().sum(dim=axes)
    power = target.square().sum(dim=axes).clamp_min(1e-10)
    return (error / power).mean()


def score_target(channel: torch.Tensor) -> torch.Tensor:
    magnitude = torch.sqrt(channel[:, :, :, 0].square() + channel[:, :, :, 1].square())
    magnitude = magnitude.mean(dim=2)  # average over subcarriers -> [B,64,4,4]
    flat = magnitude.flatten(2)
    minimum = flat.min(dim=-1, keepdim=True).values.unsqueeze(-1)
    maximum = flat.max(dim=-1, keepdim=True).values.unsqueeze(-1)
    return (magnitude - minimum) / (maximum - minimum + 1e-8)


def add_noise(channel: torch.Tensor, snr_db: float) -> torch.Tensor:
    sigma = float(np.sqrt(10.0 ** (-snr_db / 10.0)))
    noise = torch.randn_like(channel) * (sigma / np.sqrt(2.0))
    return channel + noise


def load_hdf5(path: Path, key: str, max_samples: int | None = None) -> torch.Tensor:
    with h5py.File(path, "r") as handle:
        if key not in handle:
            raise KeyError(f"HDF5 key '{key}' not found in {path}")
        array = handle[key]
        count = len(array) if max_samples is None else min(len(array), max_samples)
        data = torch.from_numpy(array[:count]).float()
    expected = (Config.M, Config.K, 2, Config.N_X, Config.N_Y)
    if tuple(data.shape[1:]) != expected:
        raise ValueError(
            f"Expected HDF5 dataset shape [N,{','.join(map(str, expected))}], "
            f"got {tuple(data.shape)}"
        )
    return data


def train(args: argparse.Namespace) -> Path:
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = torch.device("cuda" if args.device == "auto" and torch.cuda.is_available()
                          else "cpu" if args.device == "auto" else args.device)
    if device.type == "cpu":
        torch.set_num_threads(args.cpu_threads)

    Config.HIDDEN_DIM = args.width
    Config.DEPTH = args.depth
    Config.NUM_HEADS = args.heads

    data = load_hdf5(args.data, args.dataset_key, args.max_samples)
    if len(data) < 2:
        raise ValueError("At least two channel realizations are required")
    loader = DataLoader(TensorDataset(data), batch_size=args.batch_size, shuffle=True,
                        num_workers=0, drop_last=False)

    model = FractalDiT(depth=Config.DEPTH).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=Config.LR,
                                  weight_decay=Config.WEIGHT_DECAY)
    scheduler = torch.optim.lr_scheduler.StepLR(
        optimizer, step_size=Config.SCHEDULER_STEP, gamma=Config.SCHEDULER_GAMMA
    )
    amp_enabled = device.type == "cuda"
    scaler = GradScaler("cuda", enabled=amp_enabled)
    args.output.mkdir(parents=True, exist_ok=True)

    for epoch in range(args.epochs):
        model.train()
        total_loss = total_nmse = total_score = 0.0
        seen = 0
        for (target,) in loader:
            target = target.to(device, non_blocking=True)
            batch_size = target.shape[0]

            # Initial probe: random in training, as stated in the response letter.
            probe_mask = initial_probe_mask(batch_size, training=True, device=device)
            probe_noisy = add_noise(target, Config.TRAIN_SNR_DB)
            probe_y = probe_noisy * probe_mask.unsqueeze(2)
            with torch.no_grad():
                _, probe_scores, _ = model(probe_y, probe_mask, return_attn=False)

            p = int(torch.randint(1, Config.LOCAL_CANDIDATES + 1, (1,)).item())
            train_mask = make_training_mask(probe_scores.detach(), p, device=device)
            noisy = add_noise(target, Config.TRAIN_SNR_DB)
            observation = noisy * train_mask.unsqueeze(2)
            target_scores = score_target(target)

            optimizer.zero_grad(set_to_none=True)
            with autocast(device_type=device.type, enabled=amp_enabled):
                prediction, predicted_scores, _ = model(observation, train_mask, return_attn=False)
                loss_recon = nmse_loss(prediction, target)
                loss_score = F.mse_loss(predicted_scores.squeeze(2), target_scores)
                loss = loss_recon + Config.SCORE_LOSS_WEIGHT * loss_score
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()

            total_loss += float(loss.detach()) * batch_size
            total_nmse += float(loss_recon.detach()) * batch_size
            total_score += float(loss_score.detach()) * batch_size
            seen += batch_size

        scheduler.step()
        print(
            f"Epoch {epoch + 1:03d}/{args.epochs:03d} "
            f"loss={total_loss / seen:.6f} "
            f"NMSE={10*np.log10(total_nmse / seen + 1e-12):.3f} dB "
            f"score_loss={total_score / seen:.6f}", flush=True
        )
        checkpoint = {
            "epoch": epoch + 1,
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "scheduler_state_dict": scheduler.state_dict(),
            "config": {"width": args.width, "depth": args.depth, "heads": args.heads},
        }
        torch.save(checkpoint, args.output / "dbfat_checkpoint.pt")

    return args.output / "dbfat_checkpoint.pt"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True,
                        help="Existing HDF5 file containing the 'channel' dataset")
    parser.add_argument("--dataset-key", default="channel")
    parser.add_argument("--max-samples", type=int, default=None)
    parser.add_argument("--epochs", type=int, default=Config.EPOCHS)
    parser.add_argument("--batch-size", type=int, default=Config.BATCH_SIZE)
    parser.add_argument("--width", type=int, default=Config.HIDDEN_DIM)
    parser.add_argument("--depth", type=int, default=Config.DEPTH)
    parser.add_argument("--heads", type=int, default=Config.NUM_HEADS)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--cpu-threads", type=int, default=2)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--output", type=Path, default=Path("checkpoints"))
    args = parser.parse_args()
    if args.epochs < 1 or args.batch_size < 1 or args.width < 1 or args.depth < 1:
        parser.error("epochs, batch size, width and depth must be positive")
    if args.width % args.heads:
        parser.error("width must be divisible by heads")
    if args.device == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA requested but not available")
    checkpoint = train(args)
    print(f"Saved checkpoint: {checkpoint}")


if __name__ == "__main__":
    main()
