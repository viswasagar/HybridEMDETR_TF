"""
Offline LCNR (Local Contrast-to-Noise Ratio) computation for IIG dataset.

Formula:
    LCNR = |mu_gas - mu_bg| / (sigma_bg + 1e-6)

where:
    mu_gas   = mean pixel intensity inside the annotated bounding box
    mu_bg    = mean pixel intensity in the expanded background region (eta=1.5x)
               EXCLUDING the inner box itself
    sigma_bg = std of background region

Usage:
    python data/compute_lcnr.py --config configs/base.yaml
    python data/compute_lcnr.py --config configs/base.yaml --dry_run
"""
import os
import sys
import json
import argparse
from collections import defaultdict

import numpy as np
from PIL import Image
from tqdm import tqdm

# Allow running from project root
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def load_config(config_path: str) -> dict:
    import yaml
    with open(config_path) as f:
        cfg = yaml.safe_load(f)
    # Handle _base_ inheritance
    if "_base_" in cfg:
        base_path = os.path.join(os.path.dirname(config_path), cfg["_base_"])
        with open(base_path) as f:
            base = yaml.safe_load(f)
        # Deep merge: cfg overrides base
        for k, v in cfg.items():
            if k == "_base_":
                continue
            if isinstance(v, dict) and isinstance(base.get(k), dict):
                base[k].update(v)
            else:
                base[k] = v
        cfg = base
    return cfg


def resolve_path(file_name: str, img_root: str) -> str:
    rel = file_name.replace("hongwai/", "", 1)
    return os.path.join(img_root, rel)


def compute_lcnr(arr: np.ndarray, bbox: list, eta: float = 1.5) -> float:
    """
    Compute LCNR for one annotation.

    Args:
        arr:   (H, W) grayscale float32 pixel array.
        bbox:  [x, y, w, h] in absolute pixels (original image coords, before letterbox).
        eta:   expansion factor for background region (1.5 = 1.5× box size).

    Returns:
        LCNR value (float >= 0).
    """
    H, W = arr.shape
    x, y, bw, bh = bbox
    x, y, bw, bh = int(x), int(y), int(bw), int(bh)

    # Clamp inner box to image bounds
    x1 = max(0, x);    y1 = max(0, y)
    x2 = min(W, x + bw); y2 = min(H, y + bh)

    gas_region = arr[y1:y2, x1:x2]
    if gas_region.size == 0:
        return 0.0

    mu_gas = float(gas_region.mean())

    # Expanded background region (eta × box size, centered on box)
    cx = x + bw / 2;  cy = y + bh / 2
    ew = int(bw * eta); eh = int(bh * eta)
    ex1 = max(0, int(cx - ew / 2)); ey1 = max(0, int(cy - eh / 2))
    ex2 = min(W, int(cx + ew / 2)); ey2 = min(H, int(cy + eh / 2))

    expanded = arr[ey1:ey2, ex1:ex2].copy()

    # Mask out the inner gas box from background
    mask = np.ones(expanded.shape, dtype=bool)
    iy = y1 - ey1; ix = x1 - ex1
    iy2 = iy + (y2 - y1); ix2 = ix + (x2 - x1)
    iy  = max(0, iy);  ix  = max(0, ix)
    iy2 = min(expanded.shape[0], iy2)
    ix2 = min(expanded.shape[1], ix2)
    mask[iy:iy2, ix:ix2] = False

    bg_pixels = expanded[mask]
    if bg_pixels.size < 4:
        return 0.0

    mu_bg    = float(bg_pixels.mean())
    sigma_bg = float(bg_pixels.std())
    lcnr     = abs(mu_gas - mu_bg) / (sigma_bg + 1e-6)

    return float(lcnr)


def main() -> None:
    parser = argparse.ArgumentParser(description="Compute offline LCNR cache for IIG dataset.")
    parser.add_argument("--config",  default="configs/base.yaml", help="Path to config YAML.")
    parser.add_argument("--dry_run", action="store_true", help="Process only 50 annotations for testing.")
    args = parser.parse_args()

    cfg      = load_config(args.config)
    img_root = cfg["dataset"]["img_root"]
    out_path = cfg["dataset"]["lcnr_cache"]

    ann_files = [
        cfg["dataset"]["train_ann"],
        cfg["dataset"]["test_ann"],
    ]

    # Load all annotations from both splits
    all_annotations = []
    all_images_map  = {}  # image_id -> file_name

    for ann_file in ann_files:
        with open(ann_file) as f:
            data = json.load(f)
        for img_info in data["images"]:
            all_images_map[img_info["id"]] = img_info["file_name"]
        all_annotations.extend(data["annotations"])

    if args.dry_run:
        all_annotations = all_annotations[:50]
        print(f"[DRY RUN] Processing {len(all_annotations)} annotations only.")
    else:
        print(f"[compute_lcnr] Processing {len(all_annotations)} annotations "
              f"from {len(all_images_map)} images...")

    # ── Compute LCNR ──────────────────────────────────────────────────────────
    # Cache format: {str(image_id): {str(ann_id): lcnr_value}}
    cache: dict = defaultdict(dict)
    lcnr_values = []
    skipped = 0

    # Group annotations by image to avoid loading each image multiple times
    anns_by_img: dict = defaultdict(list)
    for ann in all_annotations:
        anns_by_img[ann["image_id"]].append(ann)

    for img_id, anns in tqdm(anns_by_img.items(), desc="Computing LCNR", unit="img"):
        file_name = all_images_map.get(img_id)
        if file_name is None:
            skipped += len(anns)
            continue

        img_path = resolve_path(file_name, img_root)
        if not os.path.exists(img_path):
            skipped += len(anns)
            continue

        try:
            arr = np.array(Image.open(img_path).convert("L"), dtype=np.float32)
        except Exception as e:
            print(f"[WARNING] Failed to load {img_path}: {e}")
            skipped += len(anns)
            continue

        for ann in anns:
            lcnr = compute_lcnr(arr, ann["bbox"])
            cache[str(img_id)][str(ann["id"])] = round(lcnr, 6)
            lcnr_values.append(lcnr)

    # ── Save cache ────────────────────────────────────────────────────────────
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    with open(out_path, "w") as f:
        json.dump(cache, f)

    # ── Print statistics ──────────────────────────────────────────────────────
    if lcnr_values:
        arr_v = np.array(lcnr_values)
        sep = "-" * 50
        print(f"\n{sep}")
        print(f"  LCNR Statistics ({len(lcnr_values)} annotations)")
        print(sep)
        print(f"  Min:      {arr_v.min():.4f}")
        print(f"  Max:      {arr_v.max():.4f}")
        print(f"  Mean:     {arr_v.mean():.4f}")
        print(f"  Median:   {np.median(arr_v):.4f}")
        print(f"  P10:      {np.percentile(arr_v, 10):.4f}")
        print(f"  P33:      {np.percentile(arr_v, 33):.4f}  <- weak/moderate boundary")
        print(f"  P67:      {np.percentile(arr_v, 67):.4f}  <- moderate/strong boundary")
        print(f"  P90:      {np.percentile(arr_v, 90):.4f}")
        print(f"  Skipped:  {skipped}")
        print(sep)
        print(f"  Saved -> {out_path}")
        print(f"{sep}\n")


if __name__ == "__main__":
    main()
