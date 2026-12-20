import argparse
import csv
import json
import math
import os
import platform
import random
import subprocess
import sys
import time
from datetime import datetime, timezone

os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import DataLoader

from dataset import ProbavDataset
from models.adat import ADAT
from models.baselines import EDSR, EDSRDual, SRCNN
from models.multi_image import AgenticMultiFrameTransformer


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


class MaskedLoss(nn.Module):
    """
    Cloud-masked loss computed strictly on clear pixels (mask == 1).
    Modes:
      - masked_l1: pure Masked L1 loss
      - masked_mse: pure Masked MSE loss
      - progressive: Masked L1 through `warmup_epoch`, then linear blend to Masked MSE over `blend_epochs`
    """

    def __init__(self, mode: str = "progressive", warmup_epoch: int = 10, blend_epochs: int = 10):
        super().__init__()
        self.mode = mode
        self.warmup_epoch = warmup_epoch
        self.blend_epochs = max(1, blend_epochs)
        self.epoch = 1

    def set_epoch(self, epoch: int) -> None:
        self.epoch = epoch

    def _masked_l1(self, pred: torch.Tensor, target: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        return (F.l1_loss(pred, target, reduction="none") * mask).sum() / (mask.sum() + 1e-8)

    def _masked_mse(self, pred: torch.Tensor, target: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        return (F.mse_loss(pred, target, reduction="none") * mask).sum() / (mask.sum() + 1e-8)

    def forward(self, pred: torch.Tensor, target: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        if self.mode == "masked_l1":
            return self._masked_l1(pred, target, mask)
        if self.mode == "masked_mse":
            return self._masked_mse(pred, target, mask)
        if self.epoch <= self.warmup_epoch:
            return self._masked_l1(pred, target, mask)
        alpha = min(1.0, (self.epoch - self.warmup_epoch) / float(self.blend_epochs))
        return (1.0 - alpha) * self._masked_l1(pred, target, mask) + alpha * self._masked_mse(pred, target, mask)


def masked_batch_psnr(pred: torch.Tensor, target: torch.Tensor, mask: torch.Tensor) -> float:
    denom = mask.sum().item()
    if denom < 1.0:
        return float("nan")
    mse = (((pred - target) * mask) ** 2).sum().item() / denom
    if mse <= 1e-12:
        return 100.0
    return -10.0 * math.log10(mse)


def build_model(model_name: str, scale: int, embed_dim: int, num_blocks: int, num_frames: int) -> nn.Module:
    if model_name == "srcnn":
        return SRCNN(in_channels=1, out_channels=1, scale=scale)
    if model_name == "edsr":
        return EDSR(in_channels=1, out_channels=1, num_features=embed_dim, num_blocks=num_blocks, scale=scale)
    if model_name == "edsr2":
        return EDSRDual(out_channels=1, num_features=embed_dim, num_blocks=num_blocks, scale=scale)
    if model_name == "adat":
        return ADAT(
            in_channels=1,
            out_channels=1,
            embed_dim=embed_dim,
            num_encoder_blocks=num_blocks,
            scale=scale,
        )
    if model_name == "amst":
        return AgenticMultiFrameTransformer(
            scale=scale,
            num_frames=num_frames,
            num_features=embed_dim,
            num_blocks=num_blocks,
        )
    raise ValueError(f"Unsupported model: {model_name}")


def describe_hardware(device: torch.device) -> dict:
    info = {
        "device": str(device),
        "torch_version": torch.__version__,
        "platform": platform.platform(),
        "processor": platform.processor() or "unknown",
    }
    if device.type == "cuda":
        info["gpu_name"] = torch.cuda.get_device_name(device)
        info["cuda_version"] = torch.version.cuda
    return info


def main():
    parser = argparse.ArgumentParser(
        description="Seeded, resumable PROBA-V training script (works on Kaggle, Colab, and local GPU/CPU)."
    )
    parser.add_argument("--model", type=str, required=True, choices=["srcnn", "edsr", "edsr2", "adat", "amst"])
    parser.add_argument("--root_dir", type=str, default="data/probav", help="Root PROBA-V directory")
    parser.add_argument("--split", type=str, default="train", help="Folder containing HR ground truth")
    parser.add_argument("--band", type=str, default="RED", choices=["RED", "NIR"])
    parser.add_argument("--split_file", type=str, default="splits/probav_red_split.json")
    parser.add_argument("--scale", type=int, default=3)
    parser.add_argument("--embed_dim", type=int, default=64)
    parser.add_argument("--num_blocks", type=int, default=None, help="Defaults: adat=8, amst=4, edsr=16")
    parser.add_argument("--num_frames", type=int, default=9)
    parser.add_argument("--epochs", type=int, default=50, help="Fixed epoch budget (no peeking at val)")
    parser.add_argument("--batch_size", type=int, default=8)
    parser.add_argument("--lr", type=float, default=5e-4)
    parser.add_argument("--eta_min", type=float, default=1e-6)
    parser.add_argument("--patch_size", type=int, default=64)
    parser.add_argument("--loss", type=str, default="progressive", choices=["progressive", "masked_l1", "masked_mse"])
    parser.add_argument("--mse_warmup_epoch", type=int, default=10)
    parser.add_argument("--mse_blend_epochs", type=int, default=10)
    parser.add_argument("--grad_clip", type=float, default=1.0)
    parser.add_argument("--augment", action="store_true", help="Enable synchronized flips and 90-deg rotations")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--num_workers", type=int, default=0)
    parser.add_argument("--out_dir", type=str, default="runs", help="Base directory for checkpoints and logs")
    parser.add_argument("--run_name", type=str, default=None, help="Defaults to <model>_<band>_seed<seed>")
    parser.add_argument("--resume", action="store_true", help="Resume from <run_dir>/checkpoint_last.pt")
    parser.add_argument("--eval_val", action="store_true", help="Evaluate final checkpoint once on val after training")
    parser.add_argument("--device", type=str, default="auto", choices=["auto", "cpu", "cuda"])
    parser.add_argument(
        "--allow_fallback",
        action="store_true",
        help="Allow training on local synthetic fallback data (for debugging ONLY — never for paper results)",
    )
    args = parser.parse_args()

    if args.num_blocks is None:
        args.num_blocks = {"adat": 8, "amst": 4, "edsr": 16, "edsr2": 16, "srcnn": 0}[args.model]

    device = torch.device("cuda" if (args.device == "auto" and torch.cuda.is_available()) else ("cpu" if args.device == "auto" else args.device))
    set_seed(args.seed)

    if not os.path.exists(args.split_file):
        raise FileNotFoundError(
            f"Split file '{args.split_file}' not found. Run make_split.py first to lock a disjoint split."
        )
    with open(args.split_file, "r", encoding="utf-8") as f:
        split_meta = json.load(f)

    train_ds = ProbavDataset(
        root_dir=args.root_dir,
        split=args.split,
        band=args.band,
        num_frames=args.num_frames,
        is_train=True,
        patch_size=args.patch_size,
        scale=args.scale,
        split_file=args.split_file,
        subset="train",
        augment=args.augment,
    )

    if train_ds.is_fallback_layout and not args.allow_fallback:
        raise RuntimeError(
            "Refusing to train on local synthetic fallback data! "
            "Extract the official ESA PROBA-V dataset first (or pass --allow_fallback strictly for debugging)."
        )

    run_name = args.run_name or f"{args.model}_{args.band.lower()}_seed{args.seed}"
    run_dir = os.path.join(args.out_dir, run_name)
    os.makedirs(run_dir, exist_ok=True)

    ckpt_last_path = os.path.join(run_dir, "checkpoint_last.pt")
    final_weights_path = os.path.join(run_dir, "final_weights.pth")
    config_path = os.path.join(run_dir, "config.json")
    log_csv_path = os.path.join(run_dir, "train_log.csv")
    meta_json_path = os.path.join(run_dir, "run_meta.json")

    generator = torch.Generator()
    generator.manual_seed(args.seed)
    loader = DataLoader(
        train_ds,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=(device.type == "cuda"),
        generator=generator,
    )

    model = build_model(args.model, args.scale, args.embed_dim, args.num_blocks, args.num_frames).to(device)
    param_count = sum(p.numel() for p in model.parameters())

    criterion = MaskedLoss(
        mode=args.loss,
        warmup_epoch=args.mse_warmup_epoch,
        blend_epochs=args.mse_blend_epochs,
    )
    optimizer = optim.Adam(model.parameters(), lr=args.lr, betas=(0.9, 0.999))
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs, eta_min=args.eta_min)

    start_epoch = 1
    total_train_sec = 0.0

    if args.resume and os.path.exists(ckpt_last_path):
        ckpt = torch.load(ckpt_last_path, map_location=device, weights_only=False)
        model.load_state_dict(ckpt["model_state"])
        optimizer.load_state_dict(ckpt["optimizer_state"])
        scheduler.load_state_dict(ckpt["scheduler_state"])
        if hasattr(scheduler, "T_max") and scheduler.T_max != args.epochs:
            raise ValueError(
                f"Cannot resume with --epochs {args.epochs}: checkpoint was saved with T_max={scheduler.T_max}. "
                "Pass the same --epochs value used when starting the run."
            )
        start_epoch = int(ckpt["epoch"]) + 1
        total_train_sec = float(ckpt.get("total_train_sec", 0.0))
        if "py_rng_state" in ckpt:
            random.setstate(ckpt["py_rng_state"])
        if "np_rng_state" in ckpt:
            np.random.set_state(ckpt["np_rng_state"])
        if "torch_rng_state" in ckpt:
            torch.set_rng_state(ckpt["torch_rng_state"].cpu())
        print(f"Resumed '{run_name}' from epoch {start_epoch - 1}/{args.epochs} ({ckpt_last_path})")
    elif args.resume:
        print(f"No checkpoint found at {ckpt_last_path}; starting fresh.")

    cfg_payload = {
        "model": args.model,
        "scale": args.scale,
        "embed_dim": args.embed_dim,
        "num_encoder_blocks": args.num_blocks if args.model == "adat" else None,
        "num_blocks": args.num_blocks if args.model in ("amst", "edsr", "edsr2") else None,
        "num_frames": args.num_frames if args.model == "amst" else None,
        "band": args.band,
        "seed": args.seed,
    }
    with open(config_path, "w", encoding="utf-8") as f:
        json.dump(cfg_payload, f, indent=2)

    print("=" * 72)
    print(f"  Run: {run_name} | Model: {args.model.upper()} | Params: {param_count:,}")
    print(f"  Train scenes: {len(train_ds)} | Split SHA: {split_meta.get('sha256', '')[:12]}... | Kind: {split_meta.get('dataset_kind')}")
    print(f"  Epochs: {start_epoch}..{args.epochs} (fixed budget — val untouched) | BS: {args.batch_size} | Patch: {args.patch_size}")
    print(f"  Loss: {args.loss} | LR: {args.lr} -> {args.eta_min} | Augment: {args.augment} | Seed: {args.seed} | Device: {device}")
    print("=" * 72)

    write_header = not (args.resume and os.path.exists(log_csv_path) and start_epoch > 1)
    csv_mode = "w" if write_header else "a"

    with open(log_csv_path, csv_mode, newline="", encoding="utf-8") as csv_file:
        writer = csv.writer(csv_file)
        if write_header:
            writer.writerow(["epoch", "train_loss", "train_masked_psnr_db", "lr", "epoch_sec"])

        for epoch in range(start_epoch, args.epochs + 1):
            t_ep = time.perf_counter()
            model.train()
            criterion.set_epoch(epoch)

            loss_sum = 0.0
            psnr_sum = 0.0
            psnr_n = 0
            batches = 0

            for batch in loader:
                hr = batch["hr"].to(device)
                qm_hr = batch["qm_hr"].to(device)

                if args.model in ("srcnn", "edsr"):
                    lr1 = batch["lr1"].to(device)
                    out = model(lr1)
                elif args.model in ("adat", "edsr2"):
                    lr1 = batch["lr1"].to(device)
                    lr2 = batch["lr2"].to(device)
                    out = model(lr1, lr2)
                else:
                    lr_seq = batch["lr_seq"].to(device)
                    out = model(lr_seq)

                if out.shape != hr.shape:
                    raise ValueError(
                        f"Model output shape {tuple(out.shape)} != HR shape {tuple(hr.shape)}."
                    )

                out_c = torch.clamp(out, 0.0, 1.0)
                loss = criterion(out, hr, qm_hr)

                optimizer.zero_grad()
                loss.backward()
                if args.grad_clip > 0:
                    torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
                optimizer.step()

                loss_sum += float(loss.item())
                bp = masked_batch_psnr(out_c.detach(), hr.detach(), qm_hr.detach())
                if math.isfinite(bp):
                    psnr_sum += bp
                    psnr_n += 1
                batches += 1

            scheduler.step()
            ep_sec = time.perf_counter() - t_ep
            total_train_sec += ep_sec

            avg_loss = loss_sum / max(1, batches)
            avg_psnr = (psnr_sum / psnr_n) if psnr_n else float("nan")
            lr_now = float(optimizer.param_groups[0]["lr"])

            writer.writerow([epoch, f"{avg_loss:.6f}", f"{avg_psnr:.4f}", f"{lr_now:.6e}", f"{ep_sec:.2f}"])
            csv_file.flush()

            # Save resumable checkpoint every epoch (safe for Colab/Kaggle disconnects)
            torch.save(
                {
                    "epoch": epoch,
                    "model_state": model.state_dict(),
                    "optimizer_state": optimizer.state_dict(),
                    "scheduler_state": scheduler.state_dict(),
                    "total_train_sec": total_train_sec,
                    "py_rng_state": random.getstate(),
                    "np_rng_state": np.random.get_state(),
                    "torch_rng_state": torch.get_rng_state(),
                    "config": cfg_payload,
                },
                ckpt_last_path,
            )

            print(
                f"Epoch [{epoch:3d}/{args.epochs}]  loss={avg_loss:.5f}  "
                f"train_mPSNR={avg_psnr:.2f} dB  lr={lr_now:.2e}  ({ep_sec:.1f}s)",
                flush=True,
            )

    # Save final raw state_dict (fixed-epoch protocol: no validation peeking!)
    torch.save(model.state_dict(), final_weights_path)
    meta = {
        "completed_utc": datetime.now(timezone.utc).isoformat(),
        "run_name": run_name,
        "args": vars(args),
        "config": cfg_payload,
        "parameter_count": param_count,
        "final_weights_bytes": os.path.getsize(final_weights_path),
        "split_sha256": split_meta.get("sha256"),
        "dataset_kind": split_meta.get("dataset_kind"),
        "is_fallback_layout": train_ds.is_fallback_layout,
        "train_scene_count": len(train_ds),
        "total_train_sec": round(total_train_sec, 2),
        "hardware": describe_hardware(device),
        "checkpoint_selection": "fixed_epoch_final_checkpoint_no_val_peeking",
    }
    with open(meta_json_path, "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)

    print(f"Saved final weights -> {final_weights_path} ({param_count:,} params)")
    print(f"Saved run metadata  -> {meta_json_path}")

    if args.eval_val:
        eval_out = os.path.join(run_dir, "val_eval")
        cmd = [
            sys.executable,
            "evaluate_probav.py",
            "--model", args.model,
            "--root_dir", args.root_dir,
            "--split", args.split,
            "--band", args.band,
            "--split_file", args.split_file,
            "--subset", "val",
            "--config", config_path,
            "--weights", final_weights_path,
            "--scale", str(args.scale),
            "--tag", f"seed{args.seed}",
            "--out_dir", eval_out,
            "--device", args.device,
        ]
        print("Running single final validation evaluation:", " ".join(cmd))
        subprocess.run(cmd, check=True)


if __name__ == "__main__":
    main()
