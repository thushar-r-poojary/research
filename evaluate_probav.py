import argparse
import csv
import json
import math
import os
import platform
import time
from datetime import datetime, timezone
from typing import Dict, Tuple

os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

import torch
import torch.nn.functional as F

from dataset import ProbavDataset
from models.adat import ADAT
from models.baselines import EDSR, EDSRDual, SRCNN
from models.multi_image import AgenticMultiFrameTransformer


def compute_masked_psnr(sr: torch.Tensor, hr: torch.Tensor, mask: torch.Tensor) -> float:
    """Plain masked PSNR (dB) on clear pixels without shift or brightness compensation."""
    sr64 = sr.to(torch.float64)
    hr64 = hr.to(torch.float64)
    m64 = (mask > 0.5).to(torch.float64)
    denom = m64.sum().item()
    if denom < 1.0:
        return float("nan")
    mse = (((sr64 - hr64) * m64) ** 2).sum().item() / denom
    if mse <= 1e-12:
        return 100.0
    return -10.0 * math.log10(mse)


def compute_cpsnr(
    sr: torch.Tensor,
    hr: torch.Tensor,
    mask: torch.Tensor,
    max_shift: int = 3,
) -> Dict[str, float]:
    """
    Official ESA PROBA-V clear PSNR (cPSNR) with integer shift and brightness-bias compensation.

    Follows Kelvins / Märtens et al. (2019):
      - Crops a `max_shift`-pixel border from the prediction (384x384 -> 378x378 when max_shift=3).
      - Evaluates all (2*max_shift+1)^2 integer shifts of (hr, mask) against the cropped prediction.
      - Computes the mean brightness offset `bias` over clear pixels for each shift.
      - Returns the best (highest) cPSNR along with shift (dy, dx) and bias.
    """
    sr2d = sr.squeeze().to(torch.float64)
    hr2d = hr.squeeze().to(torch.float64)
    m2d = (mask.squeeze() > 0.5).to(torch.float64)

    h, w = sr2d.shape
    b = max_shift
    crop_h = h - 2 * b
    crop_w = w - 2 * b
    if crop_h <= 0 or crop_w <= 0:
        raise ValueError(f"Image size {(h, w)} is too small for max_shift={b}.")

    sr_c = sr2d[b : h - b, b : w - b]
    best_cmse = float("inf")
    best_dy = 0
    best_dx = 0
    best_bias = 0.0

    for u in range(2 * b + 1):
        for v in range(2 * b + 1):
            hr_c = hr2d[u : u + crop_h, v : v + crop_w]
            m_c = m2d[u : u + crop_h, v : v + crop_w]
            m_sum = m_c.sum().item()
            if m_sum < 1.0:
                continue
            diff = hr_c - sr_c
            bias = (diff * m_c).sum().item() / m_sum
            cmse = (((diff - bias) * m_c) ** 2).sum().item() / m_sum
            if cmse < best_cmse:
                best_cmse = cmse
                best_dy = u - b
                best_dx = v - b
                best_bias = bias

    if not math.isfinite(best_cmse):
        return {"cpsnr": float("nan"), "best_dy": 0, "best_dx": 0, "best_bias": 0.0}

    cpsnr = 100.0 if best_cmse <= 1e-12 else -10.0 * math.log10(best_cmse)
    return {"cpsnr": cpsnr, "best_dy": best_dy, "best_dx": best_dx, "best_bias": best_bias}


def _gaussian_window(win_size: int = 11, sigma: float = 1.5, device: torch.device = torch.device("cpu")) -> torch.Tensor:
    coords = torch.arange(win_size, dtype=torch.float64, device=device) - win_size // 2
    g = torch.exp(-(coords ** 2) / (2.0 * sigma ** 2))
    g = g / g.sum()
    return (g[:, None] * g[None, :]).unsqueeze(0).unsqueeze(0)


def compute_masked_ssim(
    sr: torch.Tensor,
    hr: torch.Tensor,
    mask: torch.Tensor,
    win_size: int = 11,
    sigma: float = 1.5,
) -> float:
    """
    Windowed Gaussian SSIM averaged over clear-pixel windows (data_range=1.0).
    Uses pixels where the full/central window mask is valid (m_c > 0.5).
    """
    x = sr.unsqueeze(0).unsqueeze(0).to(torch.float64) if sr.ndim == 2 else sr.reshape(1, 1, *sr.shape[-2:]).to(torch.float64)
    y = hr.unsqueeze(0).unsqueeze(0).to(torch.float64) if hr.ndim == 2 else hr.reshape(1, 1, *hr.shape[-2:]).to(torch.float64)
    m = (mask.reshape(1, 1, *mask.shape[-2:]) > 0.5).to(torch.float64)

    win = _gaussian_window(win_size, sigma, device=x.device)
    pad = win_size // 2

    # Require >95% valid mask mass inside the window to avoid cloudy border contamination
    w_mass = F.conv2d(m, win, padding=pad)
    valid = (w_mass > 0.95)
    if valid.sum().item() == 0:
        return float("nan")

    mu_x = F.conv2d(x * m, win, padding=pad) / (w_mass + 1e-12)
    mu_y = F.conv2d(y * m, win, padding=pad) / (w_mass + 1e-12)

    mu_x2 = mu_x ** 2
    mu_y2 = mu_y ** 2
    mu_xy = mu_x * mu_y

    sig_x2 = F.conv2d((x ** 2) * m, win, padding=pad) / (w_mass + 1e-12) - mu_x2
    sig_y2 = F.conv2d((y ** 2) * m, win, padding=pad) / (w_mass + 1e-12) - mu_y2
    sig_xy = F.conv2d((x * y) * m, win, padding=pad) / (w_mass + 1e-12) - mu_xy

    sig_x2 = torch.clamp(sig_x2, min=0.0)
    sig_y2 = torch.clamp(sig_y2, min=0.0)

    c1 = 0.01 ** 2
    c2 = 0.03 ** 2
    ssim_map = ((2.0 * mu_xy + c1) * (2.0 * sig_xy + c2)) / ((mu_x2 + mu_y2 + c1) * (sig_x2 + sig_y2 + c2))
    return float(ssim_map[valid].mean().item())


def build_model(args, device: torch.device) -> Tuple[object, int, int, dict]:
    """Instantiate model, load weights (if neural), and report exact parameter count + file size."""
    if args.model == "bicubic":
        return None, 0, 0, {"model": "bicubic", "scale": args.scale}

    cfg = {}
    if args.config and os.path.exists(args.config):
        with open(args.config, "r", encoding="utf-8") as f:
            cfg = json.load(f)

    scale = args.scale if args.scale is not None else cfg.get("scale", 3)
    embed_dim = args.embed_dim if args.embed_dim is not None else cfg.get("embed_dim", 64)
    if args.num_blocks is not None:
        num_blocks = args.num_blocks
    elif args.model == "adat":
        num_blocks = cfg.get("num_encoder_blocks") or 8
    else:
        num_blocks = cfg.get("num_blocks") or 4

    if args.model == "srcnn":
        model = SRCNN(in_channels=1, out_channels=1, scale=scale).to(device)
        default_weights = "weights/srcnn_final.pth"
    elif args.model == "edsr":
        edsr_blocks = args.num_blocks if args.num_blocks is not None else cfg.get("num_blocks", 16)
        model = EDSR(
            in_channels=1,
            out_channels=1,
            num_features=embed_dim,
            num_blocks=edsr_blocks,
            scale=scale,
        ).to(device)
        num_blocks = edsr_blocks
        default_weights = "weights/edsr_final.pth"
    elif args.model == "edsr2":
        edsr_blocks = args.num_blocks if args.num_blocks is not None else cfg.get("num_blocks", 16)
        model = EDSRDual(
            out_channels=1,
            num_features=embed_dim,
            num_blocks=edsr_blocks,
            scale=scale,
        ).to(device)
        num_blocks = edsr_blocks
        default_weights = "weights/edsr2_final.pth"
    elif args.model == "adat":
        model = ADAT(
            in_channels=1,
            out_channels=1,
            embed_dim=embed_dim,
            num_encoder_blocks=num_blocks,
            scale=scale,
        ).to(device)
        default_weights = "weights/adat_best.pth"
    elif args.model == "amst":
        model = AgenticMultiFrameTransformer(
            scale=scale,
            num_frames=args.num_frames,
            num_features=embed_dim,
            num_blocks=num_blocks,
        ).to(device)
        default_weights = "weights/amst_best.pth"
    else:
        raise ValueError(f"Unsupported model: {args.model}")

    weights_path = args.weights or default_weights
    if not os.path.exists(weights_path):
        raise FileNotFoundError(
            f"Checkpoint not found at '{weights_path}'. Refusing to evaluate randomly initialized weights."
        )

    state = torch.load(weights_path, map_location=device)
    model.load_state_dict(state, strict=True)
    model.eval()

    param_count = sum(p.numel() for p in model.parameters())
    ckpt_bytes = os.path.getsize(weights_path)
    meta = {
        "model": args.model,
        "scale": scale,
        "embed_dim": embed_dim,
        "num_blocks": num_blocks,
        "weights_path": weights_path,
        "checkpoint_bytes": ckpt_bytes,
    }
    return model, param_count, ckpt_bytes, meta


def describe_hardware(device: torch.device) -> dict:
    info = {
        "device": str(device),
        "torch_version": torch.__version__,
        "platform": platform.platform(),
        "processor": platform.processor() or "unknown",
        "batch_size": 1,
    }
    if device.type == "cuda":
        info["gpu_name"] = torch.cuda.get_device_name(device)
    return info


def main():
    parser = argparse.ArgumentParser(
        description="Unified PROBA-V evaluator: official cPSNR, plain masked PSNR, and windowed masked SSIM."
    )
    parser.add_argument("--model", type=str, required=True, choices=["bicubic", "srcnn", "edsr", "edsr2", "adat", "amst"])
    parser.add_argument("--root_dir", type=str, default="data/probav")
    parser.add_argument("--split", type=str, default="train", help="Folder containing HR ground truth")
    parser.add_argument("--band", type=str, default="RED", choices=["RED", "NIR"])
    parser.add_argument("--split_file", type=str, default="splits/probav_red_split.json")
    parser.add_argument("--subset", type=str, default="val", choices=["train", "val", "cal"])
    parser.add_argument("--config", type=str, default="weights/config.json")
    parser.add_argument("--weights", type=str, default=None)
    parser.add_argument("--tag", type=str, default=None, help="Optional filename suffix tag (e.g. seed42)")
    parser.add_argument("--scale", type=int, default=3)
    parser.add_argument("--embed_dim", type=int, default=None)
    parser.add_argument("--num_blocks", type=int, default=None)
    parser.add_argument("--num_frames", type=int, default=9)
    parser.add_argument("--max_shift", type=int, default=3, help="Border/shift margin for official PROBA-V cPSNR")
    parser.add_argument("--limit", type=int, default=0, help="Optional cap on scenes (0 = evaluate all in subset)")
    parser.add_argument("--out_dir", type=str, default="results")
    parser.add_argument("--device", type=str, default="auto", choices=["auto", "cpu", "cuda"])
    args = parser.parse_args()

    if args.device == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(args.device)

    split_meta = {}
    if args.split_file and os.path.exists(args.split_file):
        with open(args.split_file, "r", encoding="utf-8") as f:
            split_meta = json.load(f)
        split_file_arg = args.split_file
        subset_arg = args.subset
    else:
        raise FileNotFoundError(
            f"Split file '{args.split_file}' not found. Run make_split.py first to lock a disjoint train/val split."
        )

    ds = ProbavDataset(
        root_dir=args.root_dir,
        split=args.split,
        band=args.band,
        num_frames=args.num_frames,
        is_train=False,
        scale=args.scale,
        split_file=split_file_arg,
        subset=subset_arg,
    )

    model, param_count, ckpt_bytes, model_meta = build_model(args, device)
    hw_info = describe_hardware(device)

    n_eval = len(ds) if args.limit <= 0 else min(args.limit, len(ds))
    if n_eval == 0:
        raise RuntimeError("No scenes to evaluate.")

    # Warmup (excluded from latency timing)
    if model is not None:
        sample = ds[0]
        with torch.no_grad():
            if args.model in ("srcnn", "edsr"):
                _ = model(sample["lr1"].unsqueeze(0).to(device))
            elif args.model in ("adat", "edsr2"):
                _ = model(sample["lr1"].unsqueeze(0).to(device), sample["lr2"].unsqueeze(0).to(device))
            else:
                _ = model(sample["lr_seq"].unsqueeze(0).to(device))
        if device.type == "cuda":
            torch.cuda.synchronize()

    rows = []
    cpsnr_vals, psnr_vals, ssim_vals, lat_vals = [], [], [], []

    print("=" * 72)
    print(f"  Evaluating {args.model.upper()} | Band: {args.band} | Subset: {args.subset} ({n_eval} scenes)")
    print(f"  Split: {args.split_file} (sha256={split_meta.get('sha256', '')[:12]}...)")
    print(f"  Params: {param_count:,} | Ckpt: {ckpt_bytes:,} bytes | Device: {device}")
    if ds.is_fallback_layout:
        print("  [WARNING] Running on LOCAL SYNTHETIC FALLBACK DATA — NOT official PROBA-V!")
    print("=" * 72)

    for i in range(n_eval):
        item = ds[i]
        scene = item["filename"]
        if not item["has_hr"]:
            print(f"  [{i+1:3d}/{n_eval}] {scene} — skipped (no HR ground truth)")
            continue

        hr = item["hr"].unsqueeze(0).to(device)
        qm_hr = item["qm_hr"].unsqueeze(0).to(device)

        if device.type == "cuda":
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        with torch.no_grad():
            if args.model == "bicubic":
                lr1 = item["lr1"].unsqueeze(0).to(device)
                sr = F.interpolate(lr1, scale_factor=args.scale, mode="bicubic", align_corners=False)
            elif args.model in ("srcnn", "edsr"):
                lr1 = item["lr1"].unsqueeze(0).to(device)
                sr = model(lr1)
            elif args.model in ("adat", "edsr2"):
                lr1 = item["lr1"].unsqueeze(0).to(device)
                lr2 = item["lr2"].unsqueeze(0).to(device)
                sr = model(lr1, lr2)
            else:
                lr_seq = item["lr_seq"].unsqueeze(0).to(device)
                sr = model(lr_seq)
        if device.type == "cuda":
            torch.cuda.synchronize()
        lat_ms = (time.perf_counter() - t0) * 1000.0

        sr = torch.clamp(sr, 0.0, 1.0)
        if sr.shape[2:] != hr.shape[2:]:
            raise ValueError(
                f"Output shape {tuple(sr.shape[2:])} != HR shape {tuple(hr.shape[2:])} on scene {scene}."
            )

        c_res = compute_cpsnr(sr[0, 0], hr[0, 0], qm_hr[0, 0], max_shift=args.max_shift)
        m_psnr = compute_masked_psnr(sr[0, 0], hr[0, 0], qm_hr[0, 0])
        m_ssim = compute_masked_ssim(sr[0, 0], hr[0, 0], qm_hr[0, 0])

        row = {
            "scene": scene,
            "num_unique_frames": item["num_unique_frames"],
            "clear_fraction": round(float(qm_hr.mean().item()), 6),
            "cpsnr_db": round(c_res["cpsnr"], 4),
            "best_dy": c_res["best_dy"],
            "best_dx": c_res["best_dx"],
            "best_bias": round(c_res["best_bias"], 6),
            "masked_psnr_db": round(m_psnr, 4),
            "masked_ssim": round(m_ssim, 5),
            "latency_ms": round(lat_ms, 3),
        }
        rows.append(row)

        if math.isfinite(c_res["cpsnr"]):
            cpsnr_vals.append(c_res["cpsnr"])
        if math.isfinite(m_psnr):
            psnr_vals.append(m_psnr)
        if math.isfinite(m_ssim):
            ssim_vals.append(m_ssim)
        lat_vals.append(lat_ms)

        if (i + 1) <= 5 or (i + 1) % 10 == 0 or (i + 1) == n_eval:
            print(
                f"  [{i+1:3d}/{n_eval}] {scene}  cPSNR: {c_res['cpsnr']:6.2f} dB (shift={c_res['best_dy']:+d},{c_res['best_dx']:+d})  "
                f"mPSNR: {m_psnr:6.2f} dB  SSIM: {m_ssim:.4f}  {lat_ms:.1f} ms"
            )

    def _stats(vals):
        if not vals:
            return {"mean": None, "std": None, "n": 0}
        mean = sum(vals) / len(vals)
        var = sum((v - mean) ** 2 for v in vals) / len(vals)
        return {"mean": round(mean, 4), "std": round(math.sqrt(var), 4), "n": len(vals)}

    os.makedirs(args.out_dir, exist_ok=True)
    suffix = f"_{args.tag}" if args.tag else ""
    tag = f"{args.model}{suffix}_{args.band.lower()}_{args.subset}"
    csv_path = os.path.join(args.out_dir, f"eval_{tag}.csv")
    json_path = os.path.join(args.out_dir, f"eval_{tag}_summary.json")

    if rows:
        with open(csv_path, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            writer.writeheader()
            writer.writerows(rows)

    summary = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "model": model_meta,
        "parameter_count": param_count,
        "checkpoint_bytes": ckpt_bytes,
        "dataset": {
            "root_dir": args.root_dir,
            "band": args.band,
            "split_file": args.split_file,
            "split_sha256": split_meta.get("sha256"),
            "subset": args.subset,
            "dataset_kind": split_meta.get("dataset_kind"),
            "is_fallback_layout": ds.is_fallback_layout,
            "evaluated_scenes": len(rows),
        },
        "metrics": {
            "max_shift": args.max_shift,
            "cpsnr_db": _stats(cpsnr_vals),
            "masked_psnr_db": _stats(psnr_vals),
            "masked_ssim": _stats(ssim_vals),
            "latency_ms": _stats(lat_vals),
        },
        "hardware": hw_info,
        "csv_path": csv_path,
    }

    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print("-" * 72)
    print(f"  Mean cPSNR (shift±{args.max_shift}, bias-comp): {summary['metrics']['cpsnr_db']['mean']} ± {summary['metrics']['cpsnr_db']['std']} dB")
    print(f"  Mean Masked PSNR:                      {summary['metrics']['masked_psnr_db']['mean']} ± {summary['metrics']['masked_psnr_db']['std']} dB")
    print(f"  Mean Windowed Masked SSIM:             {summary['metrics']['masked_ssim']['mean']} ± {summary['metrics']['masked_ssim']['std']}")
    print(f"  Mean Latency (batch=1):                {summary['metrics']['latency_ms']['mean']} ms")
    print(f"  Saved CSV:  {csv_path}")
    print(f"  Saved JSON: {json_path}")
    print("=" * 72)


if __name__ == "__main__":
    main()
