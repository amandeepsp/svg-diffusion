"""Full continuous DDPM training for SVG diffusion v2."""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from svg_diffusion.data import load_from_cached
from svg_diffusion.model import DiTContinuous
from svg_diffusion.tokenizer import MAX_SEQ_LEN

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)


def get_ddpm_schedule(timesteps: int, device: torch.device, schedule: str = "linear"):
    """Return DDPM alpha schedules."""
    if schedule == "linear":
        betas = torch.linspace(1e-4, 0.02, timesteps, device=device)
    elif schedule == "cosine":
        s = 0.008
        steps = timesteps + 1
        x = torch.linspace(0, timesteps, steps, device=device)
        alphas_cumprod = torch.cos(((x / timesteps) + s) / (1 + s) * torch.pi * 0.5) ** 2
        alphas_cumprod = alphas_cumprod / alphas_cumprod[0]
        betas = 1 - (alphas_cumprod[1:] / alphas_cumprod[:-1])
        betas = torch.clamp(betas, 0.0001, 0.9999)
    else:
        raise ValueError(f"Unknown schedule: {schedule}")

    alphas = 1.0 - betas
    alphas_cumprod = torch.cumprod(alphas, dim=0)
    sqrt_ac = torch.sqrt(alphas_cumprod)
    sqrt_1mac = torch.sqrt(1.0 - alphas_cumprod)
    return {
        "betas": betas,
        "alphas": alphas,
        "alphas_cumprod": alphas_cumprod,
        "sqrt_ac": sqrt_ac,
        "sqrt_1mac": sqrt_1mac,
    }


def train(
    epochs: int = 50,
    batch_size: int = 64,
    grad_accum_steps: int = 4,
    lr: float = 1e-3,
    timesteps: int = 1000,
    schedule: str = "linear",
    max_samples: int = 20000,
    mixed_precision: bool = False,
    device: str = "mps",
    save_dir: str = "outputs/checkpoints_v2",
    resume: str = "",
) -> None:
    save_path = Path(save_dir)
    save_path.mkdir(parents=True, exist_ok=True)

    device = torch.device(device if torch.backends.mps.is_available() else "cpu")
    logger.info(f"Using device: {device}")
    logger.info(f"Batch: {batch_size}, accum: {grad_accum_steps}, effective: {batch_size * grad_accum_steps}")

    logger.info("Loading dataset...")
    dataset = load_from_cached(max_samples=max_samples)
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=True, num_workers=0)
    logger.info(f"Dataset size: {len(dataset)}")

    model = DiTContinuous(seq_len=MAX_SEQ_LEN, dim=256, n_layers=8, n_heads=8).to(device)
    logger.info(f"Model parameters: {model.count_parameters() / 1e6:.2f}M")

    use_amp = mixed_precision and device.type == "mps"
    if use_amp:
        logger.info("Using bfloat16 mixed precision")
        model = model.to(torch.bfloat16)

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    total_steps = epochs * len(loader) // grad_accum_steps
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=total_steps)

    ddpm = get_ddpm_schedule(timesteps, device, schedule=schedule)
    logger.info(f"Using {schedule} beta schedule")

    start_epoch = 0
    global_step = 0

    if resume:
        logger.info(f"Resuming from {resume}...")
        ckpt = torch.load(resume, map_location=device, weights_only=False)
        model.load_state_dict(ckpt["model"])
        optimizer.load_state_dict(ckpt["optimizer"])
        scheduler.load_state_dict(ckpt["scheduler"])
        start_epoch = ckpt["epoch"] + 1
        timesteps = ckpt.get("timesteps", timesteps)
        schedule = ckpt.get("schedule", schedule)
        logger.info(f"Resumed from epoch {start_epoch}")

    for epoch in range(start_epoch, epochs):
        model.train()
        pbar = tqdm(loader, desc=f"Epoch {epoch + 1}/{epochs} (resumed)" if resume else f"Epoch {epoch + 1}/{epochs}")
        epoch_loss = 0.0
        accum_loss = 0.0

        for step, (x0, valid_mask) in enumerate(pbar):
            x0 = x0.to(device)
            valid_mask = valid_mask.to(device)
            B = x0.size(0)

            t = torch.randint(0, timesteps, (B,), device=device)
            noise = torch.randn_like(x0)

            sqrt_ac_t = ddpm["sqrt_ac"][t].view(B, 1, 1)
            sqrt_1mac_t = ddpm["sqrt_1mac"][t].view(B, 1, 1)
            xt = sqrt_ac_t * x0 + sqrt_1mac_t * noise

            if use_amp:
                with torch.autocast(device_type="mps", dtype=torch.bfloat16):
                    pred_noise = model(xt, t)
            else:
                pred_noise = model(xt, t)

            loss = ((pred_noise - noise) ** 2).mean()
            loss = loss / grad_accum_steps

            loss.backward()
            accum_loss += loss.item()

            if (step + 1) % grad_accum_steps == 0 or (step + 1) == len(loader):
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad()
                global_step += 1

                epoch_loss += accum_loss
                pbar.set_postfix({
                    "loss": f"{accum_loss:.4f}",
                    "lr": f"{scheduler.get_last_lr()[0]:.2e}",
                })
                accum_loss = 0.0

        avg_loss = epoch_loss / (len(loader) / grad_accum_steps)
        logger.info(f"Epoch {epoch + 1} avg loss: {avg_loss:.4f}")

        if (epoch + 1) % 10 == 0 or epoch == epochs - 1:
            ckpt = save_path / f"dit_v2_epoch{epoch + 1}.pt"
            torch.save({
                "epoch": epoch,
                "model": model.state_dict(),
                "optimizer": optimizer.state_dict(),
                "scheduler": scheduler.state_dict(),
                "timesteps": timesteps,
                "schedule": schedule,
            }, ckpt)
            logger.info(f"Saved checkpoint to {ckpt}")

    final_ckpt = save_path / "dit_v2_final.pt"
    torch.save(model.state_dict(), final_ckpt)
    logger.info(f"Saved final model to {final_ckpt}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--batch_size", type=int, default=64)
    parser.add_argument("--grad_accum_steps", type=int, default=4)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--timesteps", type=int, default=1000)
    parser.add_argument("--schedule", type=str, default="linear", choices=["linear", "cosine"])
    parser.add_argument("--max_samples", type=int, default=20000)
    parser.add_argument("--mixed_precision", action="store_true", help="Use bfloat16 mixed precision on MPS")
    parser.add_argument("--device", type=str, default="mps")
    parser.add_argument("--save_dir", type=str, default="outputs/checkpoints_v2")
    parser.add_argument("--resume", type=str, default="", help="Path to checkpoint to resume from")
    args = parser.parse_args()
    train(**vars(args))
