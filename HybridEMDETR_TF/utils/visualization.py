"""
Visualization utilities for Hybrid EM-DETR detections and LCNR maps.
"""
import os
from typing import List, Optional, Tuple

import cv2
import numpy as np
import matplotlib
matplotlib.use("Agg")  # non-interactive backend for saving
import matplotlib.pyplot as plt
import matplotlib.cm as cm


# ── Colour palette ─────────────────────────────────────────────────────────────
_GT_COLOR  = (0, 255, 0)    # green — ground truth boxes
_PRED_COLOR = (0, 0, 255)   # red   — predicted boxes
_FONT = cv2.FONT_HERSHEY_SIMPLEX


def visualize_predictions(
    image: np.ndarray,
    pred_boxes: np.ndarray,    # (N, 4) normalized cxcywh
    pred_scores: np.ndarray,   # (N,)
    gt_boxes: np.ndarray,      # (M, 4) normalized cxcywh
    threshold: float = 0.5,
    image_size: int = 320,
) -> np.ndarray:
    """
    Draw predicted and ground-truth boxes on an image.

    Args:
        image: (H, W, 3) uint8 numpy array (already denormalized).
        pred_boxes: normalized (cx, cy, w, h) predictions.
        pred_scores: confidence scores per prediction.
        gt_boxes: normalized (cx, cy, w, h) ground truths.
        threshold: score threshold for displaying predictions.

    Returns:
        (H, W, 3) uint8 annotated numpy array.
    """
    vis = image.copy()
    if vis.dtype != np.uint8:
        vis = np.clip(vis, 0, 255).astype(np.uint8)
    if vis.ndim == 2:
        vis = cv2.cvtColor(vis, cv2.COLOR_GRAY2BGR)

    H, W = vis.shape[:2]

    def _norm_cxcywh_to_abs(box: np.ndarray) -> Tuple[int, int, int, int]:
        cx, cy, w, h = box
        x1 = int((cx - w / 2) * W)
        y1 = int((cy - h / 2) * H)
        x2 = int((cx + w / 2) * W)
        y2 = int((cy + h / 2) * H)
        return (max(0, x1), max(0, y1), min(W, x2), min(H, y2))

    # Draw GT boxes
    for box in gt_boxes:
        x1, y1, x2, y2 = _norm_cxcywh_to_abs(box)
        cv2.rectangle(vis, (x1, y1), (x2, y2), _GT_COLOR, 2)
        cv2.putText(vis, "GT", (x1, max(0, y1 - 4)), _FONT, 0.4, _GT_COLOR, 1)

    # Draw predictions above threshold
    for box, score in zip(pred_boxes, pred_scores):
        if score < threshold:
            continue
        x1, y1, x2, y2 = _norm_cxcywh_to_abs(box)
        cv2.rectangle(vis, (x1, y1), (x2, y2), _PRED_COLOR, 2)
        cv2.putText(vis, f"{score:.2f}", (x1, max(0, y1 - 4)), _FONT, 0.4, _PRED_COLOR, 1)

    return vis


def visualize_lcnr_map(
    weak_score_map: np.ndarray,  # (H, W) or (1, H, W) float in [0,1]
    image: Optional[np.ndarray] = None,
    alpha: float = 0.5,
) -> np.ndarray:
    """
    Create a heatmap visualization of the LCNR weak-signal map.

    Args:
        weak_score_map: 2D or 3D float array, values in [0, 1].
            High values = weak signal location.
        image: optional (H, W, 3) background image to overlay.
        alpha: blend factor when image is provided.

    Returns:
        (H, W, 3) uint8 heatmap image.
    """
    if weak_score_map.ndim == 3:
        weak_score_map = weak_score_map[0]  # remove channel dim

    # Normalize to [0, 1] and apply colormap
    norm = (weak_score_map - weak_score_map.min()) / (weak_score_map.max() - weak_score_map.min() + 1e-8)
    heatmap = (cm.jet(norm)[:, :, :3] * 255).astype(np.uint8)  # (H, W, 3)

    if image is not None:
        bg = image.copy()
        if bg.dtype != np.uint8:
            bg = np.clip(bg, 0, 255).astype(np.uint8)
        if bg.ndim == 2:
            bg = cv2.cvtColor(bg, cv2.COLOR_GRAY2BGR)
        # Resize heatmap to match image
        heatmap_resized = cv2.resize(heatmap, (bg.shape[1], bg.shape[0]), interpolation=cv2.INTER_NEAREST)
        heatmap = cv2.addWeighted(bg, 1 - alpha, heatmap_resized, alpha, 0)

    return heatmap


def save_detection_grid(
    images: List[np.ndarray],
    predictions: List[dict],  # each: {'boxes': ndarray, 'scores': ndarray}
    ground_truths: List[dict],  # each: {'boxes': ndarray}
    save_path: str,
    n: int = 8,
    threshold: float = 0.5,
) -> None:
    """
    Save a grid of n detection images side-by-side for visual inspection.

    Args:
        images: list of (H, W, 3) uint8 numpy arrays.
        predictions: list of prediction dicts.
        ground_truths: list of GT dicts.
        save_path: path to save the PNG file.
        n: number of images to include in the grid.
        threshold: score threshold for detections.
    """
    n = min(n, len(images))
    cols = 4
    rows = (n + cols - 1) // cols

    fig, axes = plt.subplots(rows, cols, figsize=(4 * cols, 4 * rows))
    axes = np.array(axes).reshape(-1)

    for i in range(len(axes)):
        ax = axes[i]
        ax.axis("off")
        if i >= n:
            continue

        vis = visualize_predictions(
            images[i],
            predictions[i].get("boxes", np.zeros((0, 4))),
            predictions[i].get("scores", np.zeros(0)),
            ground_truths[i].get("boxes", np.zeros((0, 4))),
            threshold=threshold,
        )
        ax.imshow(cv2.cvtColor(vis, cv2.COLOR_BGR2RGB))
        ax.set_title(f"img {i}", fontsize=8)

    plt.tight_layout()
    os.makedirs(os.path.dirname(save_path) if os.path.dirname(save_path) else ".", exist_ok=True)
    plt.savefig(save_path, dpi=100, bbox_inches="tight")
    plt.close(fig)
