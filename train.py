"""Flow-matching (rectified flow) training for unconditional SVG icon diffusion.

Formulation:
  x_t = (1 - t) * x_0 + t * ε        where t ∈ [0, 1], ε ~ N(0, I)
  Target velocity: v = ε - x_0  (zeroed on padding positions)
  Loss: MSE(v_θ(x_t, t), v)

Dataset: starvector/svg-icons-simple (80k icons, no labels).
"""

from __future__ import annotations

import logging
import math
import re
from pathlib import Path
from typing import Any

import torch
import tyro
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm

from svg_flow.data import _extract_path
from svg_flow.model import EMA, DiTContinuous
from svg_flow.tokenizer import MAX_SEQ_LEN, NUM_COMMANDS
from svg_flow.utils import pick_device

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)


# ── Dataset ───────────────────────────────────────────────────────────────


class IconsDataset(Dataset):
    """Loads SVGs from HuggingFace Datasets — no captions, no text encoding.

    Tokenized tensors are cached to disk; subsequent runs load in seconds.
    """

    def __init__(
        self,
        max_samples: int | None = None,
        cache_dir: str = "data/cache",
        hf_repo: str = "starvector/svg-icons-simple",
    ) -> None:
        from svg_flow.tokenizer import _extract_viewbox, path_to_continuous

        cache_path = Path(cache_dir)
        cache_path.mkdir(parents=True, exist_ok=True)
        label = f"icons_uncond_n{max_samples or 'all'}_L{MAX_SEQ_LEN}"
        cache_file = cache_path / f"{label}.pt"

        if cache_file.exists():
            logger.info(f"Loading cached tokens from {cache_file}")
            blob = torch.load(cache_file, weights_only=False)
            self.seqs = blob["seqs"]
            self.masks = blob["masks"]
            logger.info(f"IconsDataset (cached): {len(self.seqs)} samples")
            return

        from datasets import load_dataset

        logger.info(f"Loading dataset {hf_repo}...")
        ds = load_dataset(hf_repo, split="train")
        n = len(ds) if max_samples is None else min(len(ds), max_samples)
        svgs = ds["Svg"][:n]

        self.seqs: list[torch.Tensor] = []
        self.masks: list[torch.Tensor] = []
        skipped = 0
        for svg in tqdm(svgs, desc="Tokenizing SVGs", unit="svg"):
            d = _extract_path(svg)
            if d is None:
                skipped += 1
                continue
            vbx, vby, vbw, vbh = _extract_viewbox(svg)
            cont = path_to_continuous(d, vbx, vby, vbw, vbh)
            if cont is None:
                skipped += 1
                continue
            mask = cont[:, :NUM_COMMANDS].abs().max(dim=-1).values > 1e-6
            self.seqs.append(cont)
            self.masks.append(mask)

        logger.info(f"IconsDataset: kept {len(self.seqs)}, skipped {skipped}")
        torch.save({"seqs": self.seqs, "masks": self.masks}, cache_file)
        logger.info(f"Saved cache to {cache_file}")

    def __len__(self) -> int:
        return len(self.seqs)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        return self.seqs[idx], self.masks[idx]


# ── Helpers ───────────────────────────────────────────────────────────────


def lr_schedule(step: int, warmup_steps: int, total_steps: int, min_lr_ratio: float = 0.1) -> float:
    """Linear warmup → cosine decay to ``min_lr_ratio`` of base LR."""
    if step < warmup_steps:
        return (step + 1) / max(1, warmup_steps)
    progress = (step - warmup_steps) / max(1, total_steps - warmup_steps)
    progress = min(1.0, max(0.0, progress))
    cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
    return min_lr_ratio + (1.0 - min_lr_ratio) * cosine


def sample_logit_normal_t(
    batch_size: int, device: torch.device, m: float = 0.0, s: float = 1.0
) -> torch.Tensor:
    """Logit-normal timestep sampling (SD3-style).

    Concentrates mass around t=sigmoid(m), default m=0 → median t=0.5.
    Heavier tails than uniform but ~zero mass at the boundaries where
    flow-matching targets degenerate.
    """
    return torch.sigmoid(torch.randn(batch_size, device=device) * s + m)


# ── Training loop ─────────────────────────────────────────────────────────


def train(
    epochs: int = 30,
    batch_size: int = 128,
    grad_accum_steps: int = 2,
    lr: float = 1e-3,
    warmup_steps: int = 500,
    max_samples: int | None = None,
    mixed_precision: bool = True,
    device: str = "auto",
    save_dir: str = "outputs/checkpoints_uncond",
    num_workers: int = 2,
    ema_decay: float = 0.9999,
    resume: str = "",
    dim: int = 384,
    n_layers: int = 12,
    n_heads: int = 8,
    mlp_ratio: float = 4.0,
    compile_model: bool = False,
    logit_normal_t: bool = True,
    logit_normal_mean: float = 0.0,
    logit_normal_std: float = 1.0,
) -> None:
    save_path = Path(save_dir)
    save_path.mkdir(parents=True, exist_ok=True)

    device = pick_device(device)
    logger.info(f"Using device: {device}")
    logger.info(
        f"Batch: {batch_size}, accum: {grad_accum_steps}, "
        f"effective: {batch_size * grad_accum_steps}"
    )

    if device.type == "cuda":
        torch.set_float32_matmul_precision("high")
        torch.backends.cudnn.benchmark = True

    logger.info("Loading icons (unconditional)...")
    dataset = IconsDataset(max_samples=max_samples)
    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=(device.type == "cuda"),
        persistent_workers=(num_workers > 0),
        drop_last=True,
    )
    logger.info(f"Dataset size: {len(dataset)}")

    model = DiTContinuous(
        seq_len=MAX_SEQ_LEN,
        dim=dim,
        n_layers=n_layers,
        n_heads=n_heads,
        mlp_ratio=mlp_ratio,
    ).to(device)
    logger.info(
        f"Model: dim={dim}, layers={n_layers}, heads={n_heads}, "
        f"params={model.count_parameters() / 1e6:.2f}M"
    )

    use_amp = mixed_precision and device.type in ("cuda", "mps")
    amp_dtype = torch.bfloat16
    if use_amp:
        logger.info(f"Using {amp_dtype} autocast on {device.type}")

    optimizer = torch.optim.AdamW(
        model.parameters(), lr=lr, weight_decay=0.01, fused=(device.type == "cuda")
    )
    ema = EMA(model, decay=ema_decay)

    train_model: torch.nn.Module = model
    if compile_model and device.type == "cuda":
        logger.info("Compiling model with torch.compile...")
        train_model = torch.compile(model, mode="reduce-overhead", dynamic=False)  # type: ignore[assignment]

    optim_steps_per_epoch = max(1, len(loader) // grad_accum_steps)
    total_optim_steps = optim_steps_per_epoch * epochs
    logger.info(f"Total optimizer steps: {total_optim_steps} ({optim_steps_per_epoch}/epoch)")

    start_epoch = 0
    global_step = 0
    meta: dict[str, Any] = {
        "text_dim": 0,
        "uncond": True,
        "dim": dim,
        "n_layers": n_layers,
        "n_heads": n_heads,
        "mlp_ratio": mlp_ratio,
        "seq_len": MAX_SEQ_LEN,
    }

    if resume:
        logger.info(f"Resuming from {resume}...")
        ckpt = torch.load(resume, map_location=device, weights_only=False)
        model.load_state_dict(ckpt["model"], strict=False)
        optimizer.load_state_dict(ckpt["optimizer"])
        if "ema" in ckpt:
            ema.load_state_dict(ckpt["ema"])
        start_epoch = ckpt["epoch"] + 1
        global_step = ckpt.get("global_step", 0)
        logger.info(f"Resumed from epoch {start_epoch}, step {global_step}")

    logger.info("Training rectified flow (unconditional)")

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

            # Flow matching with logit-normal timestep sampling (SD3-style).
            if logit_normal_t:
                t = sample_logit_normal_t(B, device, logit_normal_mean, logit_normal_std)
            else:
                t = torch.rand(B, device=device)
            noise = torch.randn_like(x0)
            xt = (1 - t.view(B, 1, 1)) * x0 + t.view(B, 1, 1) * noise
            target_v = noise - x0
            # For padding positions, force target velocity to 0 so the model
            # learns to predict zero velocity there.
            target_v = target_v * valid_mask.unsqueeze(-1).float()
            t_mapped = (t * 1000).long()

            if use_amp:
                with torch.autocast(device_type=device.type, dtype=amp_dtype):
                    pred_v = train_model(xt, t_mapped, key_padding_mask=valid_mask).clone()
            else:
                pred_v = train_model(xt, t_mapped, key_padding_mask=valid_mask).clone()

            loss = ((pred_v - target_v) ** 2).mean()
            (loss / grad_accum_steps).backward()
            accum_loss += loss.item() / grad_accum_steps

            if (step + 1) % grad_accum_steps == 0 or (step + 1) == len(loader):
                lr_scale = lr_schedule(global_step, warmup_steps, total_optim_steps)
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
            ckpt_file = save_path / f"dit_uncond_epoch{epoch + 1}.pt"
            torch.save(
                {
                    "epoch": epoch,
                    "global_step": global_step,
                    "model": model.state_dict(),
                    "ema": ema.state_dict(),
                    "optimizer": optimizer.state_dict(),
                    "meta": meta,
                },
                ckpt_file,
            )
            logger.info(f"Saved checkpoint to {ckpt_file}")

    final_ckpt = save_path / "dit_uncond_final.pt"
    torch.save(
        {
            "epoch": epochs - 1,
            "global_step": global_step,
            "model": model.state_dict(),
            "ema": ema.state_dict(),
            "meta": meta,
        },
        final_ckpt,
    )
    logger.info(f"Saved final model to {final_ckpt}")


if __name__ == "__main__":
    tyro.cli(train)
