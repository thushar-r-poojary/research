import json
import os
import random
import re
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
from PIL import Image
import torch
from torch.utils.data import Dataset


_LR_PATTERN = re.compile(r"^lr(\d+)\.png$", re.IGNORECASE)


def find_band_dir(root_dir: str, split: str, band: str) -> str:
    """Resolve PROBA-V band directory supporting both train/RED and RED/train layouts."""
    primary = os.path.join(root_dir, split, band)
    if os.path.isdir(primary):
        return primary
    alt = os.path.join(root_dir, band, split)
    if os.path.isdir(alt):
        return alt
    return primary


def find_scene_files(scene_dir: str) -> Dict[str, object]:
    """
    Locate HR, HR quality/status map, and paired LR/QM files in a scene directory.

    Supports both:
      - Official ESA PROBA-V Kelvins layout: HR.png, SM.png, LR000.png, QM000.png
      - Local fallback layout: hr.png, qm_hr.png, lr0.png, qm_lr0.png
    """
    entries = os.listdir(scene_dir)
    by_lower = {name.lower(): name for name in entries}

    # HR target
    hr_name = by_lower.get("hr.png")
    hr_path = os.path.join(scene_dir, hr_name) if hr_name else None

    # HR quality / status map (official Kelvins uses SM.png; fallback uses qm_hr.png)
    qm_hr_name = by_lower.get("sm.png") or by_lower.get("qm_hr.png")
    qm_hr_path = os.path.join(scene_dir, qm_hr_name) if qm_hr_name else None

    # LR frames paired with their corresponding QM maps
    lr_pairs: List[Tuple[int, str, Optional[str]]] = []
    for name in entries:
        match = _LR_PATTERN.match(name)
        if not match:
            continue
        idx_str = match.group(1)
        idx_int = int(idx_str)
        # Match official QM{idx}.png or fallback qm_lr{idx}.png
        qm_candidates = [
            f"qm{idx_str}.png",
            f"qm_lr{idx_str}.png",
            f"qm{idx_int:03d}.png",
            f"qm{idx_int}.png",
        ]
        qm_name = None
        for cand in qm_candidates:
            if cand in by_lower:
                qm_name = by_lower[cand]
                break
        lr_pairs.append((idx_int, name, qm_name))

    lr_pairs.sort(key=lambda item: (item[0], item[1]))

    # Detect layout flavor (helpful for catching accidental synthetic fallback usage)
    uses_official_names = ("sm.png" in by_lower) or any(
        name.startswith("LR") and len(name) >= 9 for _, name, _ in lr_pairs
    )
    uses_fallback_names = ("qm_hr.png" in by_lower) and not uses_official_names

    return {
        "hr_path": hr_path,
        "qm_hr_path": qm_hr_path,
        "lr_pairs": [(name, qm) for _, name, qm in lr_pairs],
        "uses_fallback_names": uses_fallback_names,
    }


def load_image_tensor(path: str) -> Tuple[torch.Tensor, str]:
    """
    Load a single-channel PROBA-V PNG image and normalize to [0, 1] using dtype.

    Fixes the bug where dark 16-bit images (max <= 255) were wrongly divided by 255.
    Returns (tensor of shape (1, H, W), source_dtype_str).
    """
    with Image.open(path) as img:
        # Preserve native bit-depth for grayscale/16-bit PNGs
        if img.mode in ("RGB", "RGBA", "CMYK", "P"):
            img = img.convert("L")
        arr = np.array(img)
        src_dtype = str(arr.dtype)

    if arr.ndim == 3:
        arr = arr[..., 0]

    if arr.dtype == np.uint16:
        norm = arr.astype(np.float32) / 65535.0
    elif arr.dtype == np.uint8:
        norm = arr.astype(np.float32) / 255.0
    elif arr.dtype == np.bool_:
        norm = arr.astype(np.float32)
    elif np.issubdtype(arr.dtype, np.integer):
        # PIL mode 'I' or 'I;16' can yield int32; official PROBA-V PNGs are 16-bit unsigned range.
        if arr.max() <= 255 and arr.min() >= 0 and "16" not in src_dtype:
            norm = arr.astype(np.float32) / 255.0
        else:
            norm = arr.astype(np.float32) / 65535.0
    else:
        arr_f = arr.astype(np.float32)
        vmax = float(arr_f.max()) if arr_f.size else 0.0
        if vmax > 255.0:
            norm = arr_f / 65535.0
        elif vmax > 1.0:
            norm = arr_f / 255.0
        else:
            norm = arr_f

    norm = np.clip(norm, 0.0, 1.0).astype(np.float32)
    return torch.from_numpy(norm).unsqueeze(0), src_dtype


def load_mask_tensor(path: str) -> torch.Tensor:
    """
    Load a binary quality/status map (QMxxx.png, SM.png, or qm_*.png).

    Handles both {0, 1} (official ESA PROBA-V) and {0, 255} (8-bit masks) cleanly.
    Returns exact binary float32 tensor in {0.0, 1.0} with shape (1, H, W).
    """
    with Image.open(path) as img:
        if img.mode in ("RGB", "RGBA", "CMYK", "P"):
            img = img.convert("L")
        arr = np.array(img)

    if arr.ndim == 3:
        arr = arr[..., 0]

    if arr.dtype == np.bool_:
        mask = arr.astype(np.float32)
    elif np.issubdtype(arr.dtype, np.floating):
        mask = (arr > 0.5).astype(np.float32)
    else:
        # uint8/uint16/int32: any positive value (1 or 255) marks a clear/valid pixel
        mask = (arr > 0).astype(np.float32)

    return torch.from_numpy(mask).unsqueeze(0)


def load_split_scenes(split_file: str, subset: str, expected_band: Optional[str] = None) -> List[str]:
    """Load an explicit scene list from a JSON split file created by make_split.py."""
    with open(split_file, "r", encoding="utf-8") as f:
        data = json.load(f)

    if expected_band and data.get("band") and data["band"].upper() != expected_band.upper():
        raise ValueError(
            f"Split file band ({data['band']}) does not match requested band ({expected_band})."
        )

    splits = data.get("splits", data)
    if subset not in splits:
        raise KeyError(f"Subset '{subset}' not found in split file '{split_file}'. Keys: {list(splits.keys())}")

    scenes = list(splits[subset])
    if not scenes:
        raise ValueError(f"Subset '{subset}' in '{split_file}' is empty.")
    return scenes


class ProbavDataset(Dataset):
    """
    Dataset loader for the ESA PROBA-V Super-Resolution dataset (and local fallback layout).

    Supports:
      - RED and NIR single-channel bands
      - Official ESA filenames (HR.png, SM.png, LR###.png, QM###.png) and fallback (hr.png, qm_hr.png, lr#.png, qm_lr#.png)
      - Proper dtype-based 16-bit / 8-bit normalization
      - Exact binary quality-mask / status-map loading
      - Disjoint scene selection via split_file + subset
    """

    def __init__(
        self,
        root_dir: str = "data/probav",
        split: str = "train",
        band: str = "RED",
        num_frames: int = 9,
        is_train: bool = True,
        patch_size: int = 64,
        scale: int = 3,
        split_file: Optional[str] = None,
        subset: Optional[str] = None,
        augment: bool = False,
        warn_fallback: bool = True,
    ):
        super().__init__()
        self.root_dir = root_dir
        self.split = split
        self.band = band
        self.num_frames = num_frames
        self.is_train = is_train
        self.patch_size = patch_size
        self.scale = scale
        self.split_file = split_file
        self.subset = subset
        self.augment = augment

        self.band_dir = find_band_dir(root_dir, split, band)

        if split_file is not None:
            if subset is None:
                raise ValueError("subset ('train', 'val', or 'cal') must be specified when split_file is provided.")
            requested = load_split_scenes(split_file, subset, expected_band=band)
            self.scenes = [s for s in requested if os.path.isdir(os.path.join(self.band_dir, s))]
            missing = len(requested) - len(self.scenes)
            if missing > 0:
                raise FileNotFoundError(
                    f"{missing} scenes from split '{subset}' in '{split_file}' were not found in '{self.band_dir}'."
                )
        elif os.path.isdir(self.band_dir):
            self.scenes = sorted(
                d for d in os.listdir(self.band_dir)
                if os.path.isdir(os.path.join(self.band_dir, d)) and d.startswith("imgset")
            )
        else:
            self.scenes = []
            print(f"Warning: PROBA-V directory {self.band_dir} not found. Please extract the official ESA PROBA-V data.")

        self.is_fallback_layout = False
        if self.scenes:
            sample_meta = find_scene_files(os.path.join(self.band_dir, self.scenes[0]))
            self.is_fallback_layout = bool(sample_meta["uses_fallback_names"])
            if warn_fallback and self.is_fallback_layout:
                print(
                    f"[WARNING] Detected local synthetic fallback layout in '{self.band_dir}' "
                    f"({len(self.scenes)} scenes, lowercase lr#/qm_hr.png). "
                    "Do NOT report results on this fallback as official ESA PROBA-V results."
                )

    def __len__(self) -> int:
        return len(self.scenes)

    def _load_image(self, path: str) -> torch.Tensor:
        tensor, _ = load_image_tensor(path)
        return tensor

    def _load_qm(self, path: str) -> torch.Tensor:
        return load_mask_tensor(path)

    def __getitem__(self, idx: int) -> Dict[str, object]:
        scene = self.scenes[idx]
        scene_dir = os.path.join(self.band_dir, scene)
        meta = find_scene_files(scene_dir)
        lr_pairs = meta["lr_pairs"]

        if not lr_pairs:
            raise RuntimeError(f"No LR frames found in scene {scene} at {scene_dir}")

        # Score frames by clear-pixel count (descending), deterministic tie-break by filename
        scored = []
        for lr_name, qm_name in lr_pairs:
            if qm_name is not None:
                qm_path = os.path.join(scene_dir, qm_name)
                qm_tensor = load_mask_tensor(qm_path)
                clear_pixels = int(qm_tensor.sum().item())
            else:
                qm_tensor = None
                clear_pixels = -1
            scored.append((clear_pixels, lr_name, qm_name, qm_tensor))

        scored.sort(key=lambda item: (-item[0], item[1]))
        num_unique_frames = min(len(scored), self.num_frames)

        selected = scored[: self.num_frames]
        while len(selected) < self.num_frames:
            selected.append(selected[-1])

        lr_list = []
        qm_list = []
        for _, lr_name, qm_name, cached_qm in selected:
            lr_tensor, _ = load_image_tensor(os.path.join(scene_dir, lr_name))
            lr_list.append(lr_tensor)
            if cached_qm is not None:
                if cached_qm.shape != lr_tensor.shape:
                    raise ValueError(
                        f"QM shape {tuple(cached_qm.shape)} does not match LR shape {tuple(lr_tensor.shape)} "
                        f"in {scene}/{lr_name}."
                    )
                qm_list.append(cached_qm)
            else:
                qm_list.append(torch.ones_like(lr_tensor))

        lr_seq = torch.cat(lr_list, dim=0)  # (num_frames, H, W)
        qm_seq = torch.cat(qm_list, dim=0)  # (num_frames, H, W)

        hr_path = meta["hr_path"]
        qm_hr_path = meta["qm_hr_path"]
        has_hr = hr_path is not None and os.path.exists(hr_path)
        has_qm_hr = qm_hr_path is not None and os.path.exists(qm_hr_path)

        if has_hr:
            hr, _ = load_image_tensor(str(hr_path))
            if has_qm_hr:
                qm_hr = load_mask_tensor(str(qm_hr_path))
                if qm_hr.shape != hr.shape:
                    raise ValueError(
                        f"HR status map shape {tuple(qm_hr.shape)} does not match HR shape {tuple(hr.shape)} "
                        f"in {scene}."
                    )
            else:
                qm_hr = torch.ones_like(hr)
        else:
            hr = torch.zeros(1, lr_seq.shape[1] * self.scale, lr_seq.shape[2] * self.scale)
            qm_hr = torch.zeros_like(hr)

        # Optional synchronized random crop during training
        if self.is_train and has_hr:
            _, h, w = lr_seq.shape
            patch_lr = self.patch_size
            patch_hr = self.patch_size * self.scale

            if h > patch_lr and w > patch_lr:
                x_lr = random.randint(0, w - patch_lr)
                y_lr = random.randint(0, h - patch_lr)
                x_hr = x_lr * self.scale
                y_hr = y_lr * self.scale

                lr_seq = lr_seq[:, y_lr : y_lr + patch_lr, x_lr : x_lr + patch_lr]
                qm_seq = qm_seq[:, y_lr : y_lr + patch_lr, x_lr : x_lr + patch_lr]
                hr = hr[:, y_hr : y_hr + patch_hr, x_hr : x_hr + patch_hr]
                qm_hr = qm_hr[:, y_hr : y_hr + patch_hr, x_hr : x_hr + patch_hr]

            if self.augment:
                if random.random() < 0.5:
                    lr_seq = torch.flip(lr_seq, dims=[2])
                    qm_seq = torch.flip(qm_seq, dims=[2])
                    hr = torch.flip(hr, dims=[2])
                    qm_hr = torch.flip(qm_hr, dims=[2])
                if random.random() < 0.5:
                    lr_seq = torch.flip(lr_seq, dims=[1])
                    qm_seq = torch.flip(qm_seq, dims=[1])
                    hr = torch.flip(hr, dims=[1])
                    qm_hr = torch.flip(qm_hr, dims=[1])
                k = random.randint(0, 3)
                if k:
                    lr_seq = torch.rot90(lr_seq, k, dims=[1, 2])
                    qm_seq = torch.rot90(qm_seq, k, dims=[1, 2])
                    hr = torch.rot90(hr, k, dims=[1, 2])
                    qm_hr = torch.rot90(qm_hr, k, dims=[1, 2])

        return {
            "lr_seq": lr_seq,
            "qm_seq": qm_seq,
            "lr1": lr_seq[0:1],
            "lr2": lr_seq[1:2] if self.num_frames > 1 else lr_seq[0:1],
            "hr": hr,
            "qm_hr": qm_hr,
            "has_hr": has_hr,
            "has_qm_hr": has_qm_hr,
            "num_unique_frames": num_unique_frames,
            "is_fallback_layout": self.is_fallback_layout,
            "filename": scene,
        }


if __name__ == "__main__":
    ds = ProbavDataset(is_train=False)
    print(f"Found {len(ds)} scenes in {ds.band_dir} (fallback_layout={ds.is_fallback_layout})")
    if len(ds) > 0:
        item = ds[0]
        print(
            f"Sample {item['filename']}: lr_seq={tuple(item['lr_seq'].shape)}, "
            f"hr={tuple(item['hr'].shape)}, qm_hr_unique={torch.unique(item['qm_hr']).tolist()}, "
            f"hr_range=({item['hr'].min().item():.4f}, {item['hr'].max().item():.4f})"
        )
