import argparse
import hashlib
import json
import os
import random
from datetime import datetime, timezone

from dataset import find_band_dir, find_scene_files


def sha256_scenes(splits: dict) -> str:
    payload = json.dumps({k: sorted(v) for k, v in sorted(splits.items())}, separators=(",", ":"))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def main():
    parser = argparse.ArgumentParser(
        description="Create a fixed, seeded, disjoint train/val/(cal) split for ESA PROBA-V."
    )
    parser.add_argument("--root_dir", type=str, default="data/probav", help="Root PROBA-V directory")
    parser.add_argument("--split", type=str, default="train", help="Source folder containing HR ground truth")
    parser.add_argument("--band", type=str, default="RED", choices=["RED", "NIR"], help="Spectral band")
    parser.add_argument("--val_ratio", type=float, default=0.15, help="Fraction of scenes for validation")
    parser.add_argument(
        "--cal_ratio",
        type=float,
        default=0.0,
        help="Optional disjoint fraction of scenes for Rule-BIQA threshold calibration",
    )
    parser.add_argument("--seed", type=int, default=42, help="Random seed for deterministic shuffling")
    parser.add_argument(
        "--output",
        type=str,
        default="splits/probav_red_split.json",
        help="Output JSON path for the saved split",
    )
    parser.add_argument("--overwrite", action="store_true", help="Allow overwriting an existing split file")
    args = parser.parse_args()

    if args.val_ratio <= 0 or args.cal_ratio < 0 or (args.val_ratio + args.cal_ratio) >= 1.0:
        raise ValueError("Require val_ratio > 0, cal_ratio >= 0, and val_ratio + cal_ratio < 1.0.")

    if os.path.exists(args.output) and not args.overwrite:
        raise FileExistsError(
            f"Split file '{args.output}' already exists. Pass --overwrite to replace it (avoid changing a locked split!)."
        )

    band_dir = find_band_dir(args.root_dir, args.split, args.band)
    if not os.path.isdir(band_dir):
        raise FileNotFoundError(f"Band directory not found: {band_dir}")

    all_dirs = sorted(
        d for d in os.listdir(band_dir)
        if os.path.isdir(os.path.join(band_dir, d)) and d.startswith("imgset")
    )

    valid_scenes = []
    skipped = []
    fallback_count = 0

    for scene in all_dirs:
        meta = find_scene_files(os.path.join(band_dir, scene))
        if meta["hr_path"] and meta["lr_pairs"]:
            valid_scenes.append(scene)
            if meta["uses_fallback_names"]:
                fallback_count += 1
        else:
            skipped.append(scene)

    if len(valid_scenes) < 3:
        raise RuntimeError(f"Too few valid scenes ({len(valid_scenes)}) found in {band_dir}.")

    rng = random.Random(args.seed)
    shuffled = list(valid_scenes)
    rng.shuffle(shuffled)

    n_total = len(shuffled)
    n_val = max(1, round(n_total * args.val_ratio))
    n_cal = max(1, round(n_total * args.cal_ratio)) if args.cal_ratio > 0 else 0

    if n_val + n_cal >= n_total:
        raise ValueError("val_ratio + cal_ratio leaves no training scenes.")

    val_scenes = sorted(shuffled[:n_val])
    cal_scenes = sorted(shuffled[n_val : n_val + n_cal])
    train_scenes = sorted(shuffled[n_val + n_cal :])

    # Verify strictly disjoint partitions
    assert set(train_scenes).isdisjoint(val_scenes)
    assert set(train_scenes).isdisjoint(cal_scenes)
    assert set(val_scenes).isdisjoint(cal_scenes)
    assert len(train_scenes) + len(val_scenes) + len(cal_scenes) == n_total

    splits = {"train": train_scenes, "val": val_scenes}
    if cal_scenes:
        splits["cal"] = cal_scenes

    dataset_kind = "local_fallback_synthetic" if fallback_count > 0 else "esa_probav_official_layout"

    record = {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "root_dir": args.root_dir,
        "source_split": args.split,
        "band": args.band,
        "dataset_kind": dataset_kind,
        "seed": args.seed,
        "val_ratio": args.val_ratio,
        "cal_ratio": args.cal_ratio,
        "total_valid_scenes": n_total,
        "skipped_scenes": skipped,
        "counts": {k: len(v) for k, v in splits.items()},
        "sha256": sha256_scenes(splits),
        "splits": splits,
    }

    os.makedirs(os.path.dirname(os.path.abspath(args.output)), exist_ok=True)
    with open(args.output, "w", encoding="utf-8") as f:
        json.dump(record, f, indent=2)

    print("=" * 65)
    print(f"  Saved disjoint split -> {args.output}")
    print(f"  Source: {band_dir} | Kind: {dataset_kind}")
    print(f"  Counts: train={len(train_scenes)}, val={len(val_scenes)}" + (f", cal={len(cal_scenes)}" if cal_scenes else ""))
    print(f"  Skipped (missing HR or LR): {len(skipped)}")
    print(f"  Seed: {args.seed} | SHA-256: {record['sha256'][:16]}...")
    if dataset_kind == "local_fallback_synthetic":
        print("  [WARNING] This split is on the synthetic local fallback data, NOT real ESA PROBA-V!")
    print("=" * 65)


if __name__ == "__main__":
    main()
