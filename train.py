"""Flow-matching (rectified flow) training for unconditional SVG icon diffusion.

Formulation:
  x_t = (1 - t) * x_0 + t * ε        where t ∈ [0, 1], ε ~ N(0, I)
  Target velocity: v = ε - x_0  (zeroed on padding positions)
  Loss: MSE(v_θ(x_t, t), v)

Dataset: starvector/svg-icons-simple (80k icons, no labels).
"""

from __future__ import annotations

import argparse
import logging
import re
from pathlib import Path
from typing import Any

import pyarrow.parquet as pq
import torch
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm

from svg_flow.data import _extract_path
from svg_flow.model import DiTContinuous, EMA
from svg_flow.tokenizer import MAX_SEQ_LEN, NUM_COMMANDS
from svg_flow.utils import pick_device

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)


# ── Dataset ───────────────────────────────────────────────────────────────

class IconsDataset(Dataset):
    """Loads SVGs from parquet — no captions, no text encoding.

    Tokenized tensors are cached to disk; subsequent runs load in seconds.
    """

    def __init__(
        self,
        parquet_dir: str,
        max_samples: int = 80_000,
        cache_dir: str = "data/cache",
    ) -> None:
        from svg_flow.tokenizer import path_to_continuous, _extract_viewbox

        cache_path = Path(cache_dir)
        cache_path.mkdir(parents=True, exist_ok=True)
        cache_file = cache_path / f"icons_uncond_n{max_samples}_L{MAX_SEQ_LEN}.pt"

        if cache_file.exists():
            logger.info(f"Loading cached tokens from {cache_file}")
            blob = torch.load(cache_file, weights_only=False)
            self.seqs = blob["seqs"]
            self.masks = blob["masks"]
            logger.info(f"IconsDataset (cached): {len(self.seqs)} samples")
            return

        parquet_path = Path(parquet_dir)
        parquet_files = sorted(parquet_path.glob("train*.parquet")) or \
                        sorted(parquet_path.glob("*.parquet"))
        if not parquet_files:
            raise FileNotFoundError(f"No parquet files found in {parquet_dir}")

        self.seqs: list[torch.Tensor] = []
        self.masks: list[torch.Tensor] = []
        skipped = 0
        for pf in parquet_files:
            if len(self.seqs) >= max_samples:
                break
            tbl = pq.read_table(str(pf.resolve()))
            n = min(len(tbl), max_samples - len(self.seqs))
            svgs = tbl["Svg"].to_pylist()[:n]
            for svg in tqdm(svgs, desc=f"Tokenizing {pf.name}", unit="svg"):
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

DEFAULT_PARQUET_DIR = str(
    Path.home()
    / ".cache/huggingface/hub/datasets--starvector--svg-icons-simple"
    "/snapshots/e1918a27ba6649e856e5db0710d8a6c7046762c1/data"
)


def warmup_lr(step: int, warmup_steps: int) -> float:
    if warmup_steps <= 0:
        return 1.0
    return min(1.0, (step + 1) / warmup_steps)


# ── Training loop ─────────────────────────────────────────────────────────

def train(
    epochs: int = 30,
    batch_size: int = 64,
    grad_accum_steps: int = 2,
    lr: float = 1e-3,
    warmup_steps: int = 500,
    max_samples: int = 80_000,
    mixed_precision: bool = False,
    device: str = "auto",
    save_dir: str = "outputs/checkpoints_uncond",
    num_workers: int = 2,
    ema_decay: float = 0.999,
    resume: str = "",
    parquet_dir: str = DEFAULT_PARQUET_DIR,
) -> None:
    save_path = Path(save_dir)
    save_path.mkdir(parents=True, exist_ok=True)

    device = pick_device(device)
    logger.info(f"Using device: {device}")
    logger.info(
        f"Batch: {batch_size}, accum: {grad_accum_steps}, "
        f"effective: {batch_size * grad_accum_steps}"
    )

    logger.info(f"Loading icons (unconditional) from {parquet_dir}...")
    dataset = IconsDataset(parquet_dir=parquet_dir, max_samples=max_samples)
    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=(device.type == "cuda"),
        persistent_workers=(num_workers > 0),
    )
    logger.info(f"Dataset size: {len(dataset)}")

    model = DiTContinuous(
        seq_len=MAX_SEQ_LEN,
        dim=256,
        n_layers=8,
        n_heads=8,
    ).to(device)
    logger.info(f"Model parameters: {model.count_parameters() / 1e6:.2f}M")

    use_amp = mixed_precision and device.type in ("cuda", "mps")
    amp_dtype = torch.bfloat16
    if use_amp:
        logger.info(f"Using {amp_dtype} autocast on {device.type}")

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    ema = EMA(model, decay=ema_decay)

    start_epoch = 0
    global_step = 0
    meta: dict[str, Any] = {"text_dim": 0, "uncond": True}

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

            # Flow matching.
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
                    pred_v = model(xt, t_mapped, key_padding_mask=valid_mask)
            else:
                pred_v = model(xt, t_mapped, key_padding_mask=valid_mask)

            loss = ((pred_v - target_v) ** 2).mean()
            (loss / grad_accum_steps).backward()
            accum_loss += loss.item() / grad_accum_steps

            if (step + 1) % grad_accum_steps == 0 or (step + 1) == len(loader):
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
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch_size", type=int, default=64)
    parser.add_argument("--grad_accum_steps", type=int, default=2)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--warmup_steps", type=int, default=500)
    parser.add_argument("--max_samples", type=int, default=80_000)
    parser.add_argument("--mixed_precision", action="store_true")
    parser.add_argument("--device", type=str, default="auto", choices=["auto", "cuda", "mps", "cpu"])
    parser.add_argument("--save_dir", type=str, default="outputs/checkpoints_uncond")
    parser.add_argument("--num_workers", type=int, default=2)
    parser.add_argument("--ema_decay", type=float, default=0.999)
    parser.add_argument("--resume", type=str, default="")
    parser.add_argument("--parquet_dir", type=str, default=DEFAULT_PARQUET_DIR)
    args = parser.parse_args()
    train(**vars(args))
