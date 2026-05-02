"""Continuous DDPM training for SVG diffusion.

Notable choices:
- Coords live in [-1, 1] (matches N(0,1) noise scale).
- Padding mask is passed through attention AND used to mask the loss.
- LR schedule: linear warmup -> constant. No early stopping; pick checkpoints
  post-hoc by sample quality (see score.py).
- EMA of weights is maintained and saved alongside the live model for sampling.
"""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from svg_diffusion.data import load_from_cached
from svg_diffusion.model import DiTContinuous, EMA
from svg_diffusion.tokenizer import MAX_SEQ_LEN

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)


def pick_device(requested: str) -> torch.device:
    if requested == "cuda" and torch.cuda.is_available():
        return torch.device("cuda")
    if requested == "mps" and torch.backends.mps.is_available():
        return torch.device("mps")
    if requested == "auto":
        if torch.cuda.is_available():
            return torch.device("cuda")
        if torch.backends.mps.is_available():
            return torch.device("mps")
    return torch.device("cpu")


def get_ddpm_schedule(timesteps: int, device: torch.device, schedule: str = "linear") -> dict:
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
    return {
        "betas": betas,
        "alphas": alphas,
        "alphas_cumprod": alphas_cumprod,
        "sqrt_ac": torch.sqrt(alphas_cumprod),
        "sqrt_1mac": torch.sqrt(1.0 - alphas_cumprod),
    }


def warmup_lr(step: int, warmup_steps: int) -> float:
    """Linear warmup to 1.0, constant thereafter."""
    if warmup_steps <= 0:
        return 1.0
    return min(1.0, (step + 1) / warmup_steps)


# Loss is plain MSE — NOT masked. Verified the hard way (see experiments_v2.md
# "Epoch 10 Training Analysis"): masking the loss starves padding positions of
# gradient, and during multi-step DDPM sampling those positions random-walk
# into hundreds of bogus C segments. With unmasked MSE the model learns to
# denoise padding rows toward zero, which `continuous_to_path` truncates on
# (via the cmd-onehot channel — see is_padding_row).
#
# The key_padding_mask is still passed to attention: it cheaply prevents
# padding rows from contaminating other positions' attention without removing
# the gradient signal at those output positions.


def train(
    epochs: int = 50,
    batch_size: int = 64,
    grad_accum_steps: int = 4,
    lr: float = 1e-3,
    warmup_steps: int = 500,
    timesteps: int = 1000,
    schedule: str = "linear",
    max_samples: int = 20000,
    mixed_precision: bool = False,
    device: str = "auto",
    save_dir: str = "outputs/checkpoints_v2",
    num_workers: int = 2,
    ema_decay: float = 0.999,
    resume: str = "",
) -> None:
    save_path = Path(save_dir)
    save_path.mkdir(parents=True, exist_ok=True)

    device = pick_device(device)
    logger.info(f"Using device: {device}")
    logger.info(
        f"Batch: {batch_size}, accum: {grad_accum_steps}, "
        f"effective: {batch_size * grad_accum_steps}"
    )

    logger.info("Loading dataset...")
    dataset = load_from_cached(max_samples=max_samples)
    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=(device.type == "cuda"),
        persistent_workers=(num_workers > 0),
    )
    logger.info(f"Dataset size: {len(dataset)}")

    model = DiTContinuous(seq_len=MAX_SEQ_LEN, dim=256, n_layers=8, n_heads=8).to(device)
    logger.info(f"Model parameters: {model.count_parameters() / 1e6:.2f}M")

    # Mixed precision via autocast only — keep weights in fp32 for stable AdamW.
    use_amp = mixed_precision and device.type in ("cuda", "mps")
    amp_dtype = torch.bfloat16
    if use_amp:
        logger.info(f"Using {amp_dtype} autocast on {device.type}")

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    ema = EMA(model, decay=ema_decay)
    ddpm = get_ddpm_schedule(timesteps, device, schedule=schedule)
    logger.info(f"Using {schedule} beta schedule")

    start_epoch = 0
    global_step = 0

    if resume:
        logger.info(f"Resuming from {resume}...")
        ckpt = torch.load(resume, map_location=device, weights_only=False)
        model.load_state_dict(ckpt["model"])
        optimizer.load_state_dict(ckpt["optimizer"])
        if "ema" in ckpt:
            ema.load_state_dict(ckpt["ema"])
        start_epoch = ckpt["epoch"] + 1
        global_step = ckpt.get("global_step", 0)
        timesteps = ckpt.get("timesteps", timesteps)
        schedule = ckpt.get("schedule", schedule)
        logger.info(f"Resumed from epoch {start_epoch}, step {global_step}")

    for epoch in range(start_epoch, epochs):
        model.train()
        pbar = tqdm(loader, desc=f"Epoch {epoch + 1}/{epochs}")
        epoch_loss = 0.0
        accum_loss = 0.0
        n_optim_steps = 0

        for step, (x0, valid_mask) in enumerate(pbar):
            x0 = x0.to(device, non_blocking=True)
            valid_mask = valid_mask.to(device, non_blocking=True)
            B = x0.size(0)

            t = torch.randint(0, timesteps, (B,), device=device)
            noise = torch.randn_like(x0)

            sqrt_ac_t = ddpm["sqrt_ac"][t].view(B, 1, 1)
            sqrt_1mac_t = ddpm["sqrt_1mac"][t].view(B, 1, 1)
            xt = sqrt_ac_t * x0 + sqrt_1mac_t * noise

            if use_amp:
                with torch.autocast(device_type=device.type, dtype=amp_dtype):
                    pred_noise = model(xt, t, key_padding_mask=valid_mask)
            else:
                pred_noise = model(xt, t, key_padding_mask=valid_mask)

            loss = ((pred_noise - noise) ** 2).mean()
            (loss / grad_accum_steps).backward()
            accum_loss += loss.item() / grad_accum_steps

            if (step + 1) % grad_accum_steps == 0 or (step + 1) == len(loader):
                # Apply LR warmup before the optimizer step.
                lr_scale = warmup_lr(global_step, warmup_steps)
                for pg in optimizer.param_groups:
                    pg["lr"] = lr * lr_scale

                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
                optimizer.zero_grad()
                ema.update(model)
                global_step += 1

                epoch_loss += accum_loss
                n_optim_steps += 1
                pbar.set_postfix(
                    {
                        "loss": f"{accum_loss:.4f}",
                        "lr": f"{optimizer.param_groups[0]['lr']:.2e}",
                        "step": global_step,
                    }
                )
                accum_loss = 0.0

        avg_loss = epoch_loss / max(1, n_optim_steps)
        logger.info(f"Epoch {epoch + 1} avg loss: {avg_loss:.4f}")

        if (epoch + 1) % 10 == 0 or epoch == epochs - 1:
            ckpt_file = save_path / f"dit_v2_epoch{epoch + 1}.pt"
            torch.save(
                {
                    "epoch": epoch,
                    "global_step": global_step,
                    "model": model.state_dict(),
                    "ema": ema.state_dict(),
                    "optimizer": optimizer.state_dict(),
                    "timesteps": timesteps,
                    "schedule": schedule,
                },
                ckpt_file,
            )
            logger.info(f"Saved checkpoint to {ckpt_file}")

    final_ckpt = save_path / "dit_v2_final.pt"
    torch.save(
        {
            "epoch": epochs - 1,
            "global_step": global_step,
            "model": model.state_dict(),
            "ema": ema.state_dict(),
            "timesteps": timesteps,
            "schedule": schedule,
        },
        final_ckpt,
    )
    logger.info(f"Saved final model to {final_ckpt}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--batch_size", type=int, default=64)
    parser.add_argument("--grad_accum_steps", type=int, default=4)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--warmup_steps", type=int, default=500)
    parser.add_argument("--timesteps", type=int, default=1000)
    parser.add_argument("--schedule", type=str, default="linear", choices=["linear", "cosine"])
    parser.add_argument("--max_samples", type=int, default=20000)
    parser.add_argument("--mixed_precision", action="store_true")
    parser.add_argument("--device", type=str, default="auto", choices=["auto", "cuda", "mps", "cpu"])
    parser.add_argument("--save_dir", type=str, default="outputs/checkpoints_v2")
    parser.add_argument("--num_workers", type=int, default=2)
    parser.add_argument("--ema_decay", type=float, default=0.999)
    parser.add_argument("--resume", type=str, default="")
    args = parser.parse_args()
    train(**vars(args))
