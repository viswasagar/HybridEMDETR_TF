"""
Preprocessing pipeline for the IIG infrared gas leak dataset.

Steps:
  1. Load image (PIL) → convert to grayscale
  2. Letterbox pad 320x240 → 320x320
  3. Convert to 3-channel
  4. Normalize with dataset-specific mean/std
  5. Augment (training only)
  6. Convert bboxes from [x,y,w,h] abs → normalized [cx,cy,w,h]
"""
import os
import json
import random
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
from PIL import Image


# ── Letterbox padding ──────────────────────────────────────────────────────────

def letterbox_pad(
    img: np.ndarray,
    target_size: int = 320,
) -> Tuple[np.ndarray, Dict]:
    """
    Pad a 320x240 grayscale image to 320x320 by adding 40px top and bottom.

    Args:
        img: (H, W) grayscale float32 numpy array, H=240 W=320.
        target_size: desired square output size (default 320).

    Returns:
        (padded_img, transform_info)
        padded_img: (target_size, target_size) float32
        transform_info: {'pad_top': int, 'pad_bottom': int, 'scale': float,
                         'orig_h': int, 'orig_w': int}
    """
    orig_h, orig_w = img.shape[:2]
    pad_total = target_size - orig_h
    pad_top   = pad_total // 2          # 40 for 240→320
    pad_bottom = pad_total - pad_top    # 40

    padded = np.pad(
        img,
        ((pad_top, pad_bottom), (0, 0)),
        mode="constant",
        constant_values=0,
    )

    # Should already be target_size x target_size for the IIG dataset
    if padded.shape[0] != target_size or padded.shape[1] != target_size:
        padded = cv2.resize(padded, (target_size, target_size))

    transform_info = {
        "pad_top":    pad_top,
        "pad_bottom": pad_bottom,
        "scale":      1.0,
        "orig_h":     orig_h,
        "orig_w":     orig_w,
    }
    return padded, transform_info


def adjust_bbox_for_letterbox(
    bbox_xywh: List[float],
    transform_info: Dict,
) -> List[float]:
    """
    Adjust a bounding box for letterbox padding.

    Args:
        bbox_xywh: [x, y, w, h] in absolute pixels (original image coords).
        transform_info: dict from letterbox_pad.

    Returns:
        [x, y+pad_top, w, h] in 320x320 space (x unchanged).
    """
    x, y, w, h = bbox_xywh
    y_new = y + transform_info["pad_top"]
    return [x, y_new, w, h]


# ── Channel conversion ─────────────────────────────────────────────────────────

def to_3channel(img_gray: np.ndarray) -> np.ndarray:
    """
    Repeat a single-channel (H, W) image to (H, W, 3).

    Args:
        img_gray: (H, W) float32 or uint8 grayscale array.

    Returns:
        (H, W, 3) array.
    """
    return np.repeat(img_gray[:, :, np.newaxis], 3, axis=2)


# ── Dataset statistics ─────────────────────────────────────────────────────────

def compute_dataset_stats(
    ann_file: str,
    img_root: str,
    sample_n: int = 500,
    save_path: Optional[str] = None,
) -> Tuple[float, float]:
    """
    Compute mean and std of grayscale pixel values over a sample of training images.

    Args:
        ann_file: path to COCO annotation JSON (all_train.json).
        img_root: path to coco/ image folder.
        sample_n: number of images to sample.
        save_path: if given, save {mean, std} to this JSON file.

    Returns:
        (mean, std) as floats (pixel values in [0, 255] scale).
    """
    with open(ann_file) as f:
        data = json.load(f)

    images = data["images"]
    if sample_n < len(images):
        images = random.sample(images, sample_n)

    pixel_vals = []
    for img_info in images:
        rel = img_info["file_name"].replace("hongwai/", "", 1)
        path = os.path.join(img_root, rel)
        if not os.path.exists(path):
            continue
        arr = np.array(Image.open(path).convert("L"), dtype=np.float32)
        pixel_vals.append(arr.ravel())

    all_pixels = np.concatenate(pixel_vals)
    mean = float(all_pixels.mean())
    std  = float(all_pixels.std())

    if save_path:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        with open(save_path, "w") as f:
            json.dump({"mean": mean, "std": std, "sample_n": len(images)}, f, indent=2)

    return mean, std


def load_dataset_stats(stats_path: str) -> Tuple[float, float]:
    """Load precomputed mean/std from JSON."""
    with open(stats_path) as f:
        d = json.load(f)
    return float(d["mean"]), float(d["std"])


# ── Normalization ──────────────────────────────────────────────────────────────

def normalize(img: np.ndarray, mean: float, std: float) -> np.ndarray:
    """
    Normalize a float32 image array: (pixel - mean) / std.

    Args:
        img: (H, W) or (H, W, 3) float32 array with values in [0, 255].

    Returns:
        Normalized float32 array.
    """
    return (img.astype(np.float32) - mean) / (std + 1e-8)


def denormalize(img: np.ndarray, mean: float, std: float) -> np.ndarray:
    """
    Reverse normalization and clip to [0, 255].

    Returns:
        uint8 array.
    """
    out = img * (std + 1e-8) + mean
    return np.clip(out, 0, 255).astype(np.uint8)


# ── Augmentation ───────────────────────────────────────────────────────────────

def apply_augmentation(
    img: np.ndarray,
    bboxes: List[List[float]],
    aug_type: str = "train",
) -> Tuple[np.ndarray, List[List[float]]]:
    """
    Apply data augmentation.

    Args:
        img: (H, W) float32 grayscale image (already letterboxed, not yet normalized).
        bboxes: list of [x, y, w, h] absolute pixel coords in the padded image.
        aug_type: 'train' applies augmentations; 'val'/'test' returns unchanged.

    Returns:
        (augmented_img, adjusted_bboxes)
    """
    if aug_type != "train" or len(bboxes) == 0:
        return img, bboxes

    H, W = img.shape[:2]

    # ── Random horizontal flip (p=0.5) ──────────────────────────────────────
    if random.random() < 0.5:
        img = img[:, ::-1].copy()
        new_bboxes = []
        for (x, y, w, h) in bboxes:
            x_new = W - x - w
            new_bboxes.append([x_new, y, w, h])
        bboxes = new_bboxes

    # ── Brightness / contrast jitter (p=0.3) ────────────────────────────────
    if random.random() < 0.3:
        # brightness shift in [-20, 20] pixel units
        delta = random.uniform(-20.0, 20.0)
        img = img + delta
        # contrast scale in [0.8, 1.2]
        scale = random.uniform(0.8, 1.2)
        mean_val = img.mean()
        img = (img - mean_val) * scale + mean_val

    return img.astype(np.float32), bboxes


# ── Bounding-box coordinate conversions ───────────────────────────────────────

def xywh_to_cxcywh_norm(
    bbox: List[float],
    img_size: int = 320,
) -> List[float]:
    """
    Convert [x, y, w, h] absolute pixels → normalized [cx, cy, w, h] in [0, 1].
    """
    x, y, w, h = bbox
    cx = (x + w / 2) / img_size
    cy = (y + h / 2) / img_size
    wn = w / img_size
    hn = h / img_size
    # Clamp to [0, 1]
    cx = float(np.clip(cx, 0.0, 1.0))
    cy = float(np.clip(cy, 0.0, 1.0))
    wn = float(np.clip(wn, 0.0, 1.0))
    hn = float(np.clip(hn, 0.0, 1.0))
    return [cx, cy, wn, hn]


def xyxy_to_cxcywh_norm(
    bbox: List[float],
    img_size: int = 320,
) -> List[float]:
    """
    Convert [x1, y1, x2, y2] absolute pixels → normalized [cx, cy, w, h].
    """
    x1, y1, x2, y2 = bbox
    return xywh_to_cxcywh_norm([x1, y1, x2 - x1, y2 - y1], img_size)


def cxcywh_norm_to_xyxy(
    bbox: List[float],
    img_size: int = 320,
) -> List[float]:
    """
    Convert normalized [cx, cy, w, h] → absolute [x1, y1, x2, y2].
    """
    cx, cy, w, h = bbox
    x1 = (cx - w / 2) * img_size
    y1 = (cy - h / 2) * img_size
    x2 = (cx + w / 2) * img_size
    y2 = (cy + h / 2) * img_size
    return [x1, y1, x2, y2]


def cxcywh_norm_to_xywh(
    bbox: List[float],
    img_size: int = 320,
) -> List[float]:
    """Convert normalized cxcywh → absolute xywh."""
    x1, y1, x2, y2 = cxcywh_norm_to_xyxy(bbox, img_size)
    return [x1, y1, x2 - x1, y2 - y1]
