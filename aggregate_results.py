import argparse
import glob
import json
import math
import os
from collections import defaultdict


def _mean_std(vals):
    if not vals:
        return None, None
    mean = sum(vals) / len(vals)
    if len(vals) == 1:
        return mean, 0.0
    # Sample std (ddof=1) across seeds
    var = sum((v - mean) ** 2 for v in vals) / (len(vals) - 1)
    return mean, math.sqrt(var)


def main():
    parser = argparse.ArgumentParser(
        description="Aggregate multi-seed evaluate_probav.py JSON summaries into a mean ± std table."
    )
    parser.add_argument("--runs_dir", type=str, default="runs", help="Directory containing run folders or JSON summaries")
    parser.add_argument("--out_json", type=str, default="results/aggregate_summary.json")
    args = parser.parse_args()

    pattern = os.path.join(args.runs_dir, "**", "eval_*_summary.json")
    files = sorted(glob.glob(pattern, recursive=True))
    if not files:
        raise FileNotFoundError(f"No eval_*_summary.json files found under '{args.runs_dir}'.")

    groups = defaultdict(list)
    split_hashes = set()

    for path in files:
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
        model_name = data["model"]["model"]
        split_sha = data["dataset"].get("split_sha256")
        if split_sha:
            split_hashes.add(split_sha)
        groups[model_name].append((path, data))

    if len(split_hashes) > 1:
        print(f"[WARNING] Multiple different split SHA-256 hashes detected: {sorted(split_hashes)}")
        print("          Comparing runs evaluated on different splits is NOT valid!")

    rows = []
    print("=" * 92)
    print(f"{'Model':<10} {'Runs':<5} {'Params':>11} {'cPSNR (dB)':>18} {'mPSNR (dB)':>18} {'SSIM':>15} {'ms/scene':>10}")
    print("-" * 92)

    for model_name in sorted(groups.keys()):
        items = groups[model_name]
        cpsnr_list = [d["metrics"]["cpsnr_db"]["mean"] for _, d in items if d["metrics"]["cpsnr_db"]["mean"] is not None]
        mpsnr_list = [d["metrics"]["masked_psnr_db"]["mean"] for _, d in items if d["metrics"]["masked_psnr_db"]["mean"] is not None]
        ssim_list = [d["metrics"]["masked_ssim"]["mean"] for _, d in items if d["metrics"]["masked_ssim"]["mean"] is not None]
        lat_list = [d["metrics"]["latency_ms"]["mean"] for _, d in items if d["metrics"]["latency_ms"]["mean"] is not None]

        cm, cs = _mean_std(cpsnr_list)
        mm, ms = _mean_std(mpsnr_list)
        sm, ss = _mean_std(ssim_list)
        lm, ls = _mean_std(lat_list)
        params = items[0][1]["parameter_count"]
        fallback = any(d["dataset"].get("is_fallback_layout") for _, d in items)

        row = {
            "model": model_name,
            "num_runs": len(items),
            "parameter_count": params,
            "cpsnr_mean": round(cm, 4) if cm is not None else None,
            "cpsnr_std": round(cs, 4) if cs is not None else None,
            "masked_psnr_mean": round(mm, 4) if mm is not None else None,
            "masked_psnr_std": round(ms, 4) if ms is not None else None,
            "masked_ssim_mean": round(sm, 4) if sm is not None else None,
            "masked_ssim_std": round(ss, 4) if ss is not None else None,
            "latency_ms_mean": round(lm, 3) if lm is not None else None,
            "latency_ms_std": round(ls, 3) if ls is not None else None,
            "is_fallback_layout": fallback,
            "sources": [p for p, _ in items],
        }
        rows.append(row)

        def fmt(m, s, prec=2):
            if m is None:
                return "N/A"
            return f"{m:.{prec}f} ± {s:.{prec}f}" if len(items) > 1 else f"{m:.{prec}f}"

        print(
            f"{model_name.upper():<10} {len(items):<5} {params:>11,} "
            f"{fmt(cm, cs, 2):>18} {fmt(mm, ms, 2):>18} {fmt(sm, ss, 4):>15} {lm:>9.1f}"
        )

    print("=" * 92)
    os.makedirs(os.path.dirname(os.path.abspath(args.out_json)), exist_ok=True)
    with open(args.out_json, "w", encoding="utf-8") as f:
        json.dump({"split_hashes": sorted(split_hashes), "models": rows}, f, indent=2)
    print(f"Saved aggregate summary -> {args.out_json}")


if __name__ == "__main__":
    main()
