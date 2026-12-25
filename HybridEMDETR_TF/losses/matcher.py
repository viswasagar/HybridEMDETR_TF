"""
Hungarian matcher for Hybrid EM-DETR (TensorFlow).

Targets are PADDED tensors (TensorFlow graphs need fixed shapes):
    gt_boxes  (B, G, 4)  normalised cxcywh, zero-padded
    gt_labels (B, G)     int32, zero-padded
    gt_counts (B,)       int32, number of real boxes per image

The cost matrices are built with TF ops; only the final assignment
(scipy.optimize.linear_sum_assignment) runs in NumPy through tf.numpy_function.

match() returns an int32 tensor (B, N_q): for each query, the index of the GT box it is matched to,
or -1 if unmatched.
"""
from typing import Dict

import numpy as np
import tensorflow as tf
from scipy.optimize import linear_sum_assignment


# ── Box helpers ────────────────────────────────────────────────────────────────

def box_cxcywh_to_xyxy(boxes):
    cx, cy, w, h = tf.unstack(boxes, axis=-1)
    return tf.stack([cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2], axis=-1)


def _area(b):
    return tf.maximum(b[..., 2] - b[..., 0], 0.0) * tf.maximum(b[..., 3] - b[..., 1], 0.0)


def _giou_from_broadcast(b1, b2):
    """b1, b2 already broadcast-compatible (..., 4) xyxy -> GIoU (...)."""
    area1, area2 = _area(b1), _area(b2)
    iw = tf.maximum(tf.minimum(b1[..., 2], b2[..., 2]) - tf.maximum(b1[..., 0], b2[..., 0]), 0.0)
    ih = tf.maximum(tf.minimum(b1[..., 3], b2[..., 3]) - tf.maximum(b1[..., 1], b2[..., 1]), 0.0)
    inter = iw * ih
    union = area1 + area2 - inter
    iou = inter / (union + 1e-6)

    ew = tf.maximum(tf.maximum(b1[..., 2], b2[..., 2]) - tf.minimum(b1[..., 0], b2[..., 0]), 0.0)
    eh = tf.maximum(tf.maximum(b1[..., 3], b2[..., 3]) - tf.minimum(b1[..., 1], b2[..., 1]), 0.0)
    enc = ew * eh
    return iou - (enc - union) / (enc + 1e-6)


def generalized_box_iou(boxes1, boxes2):
    """Pairwise GIoU.  boxes1 (..., N, 4), boxes2 (..., M, 4), xyxy -> (..., N, M)."""
    return _giou_from_broadcast(boxes1[..., :, None, :], boxes2[..., None, :, :])


def paired_giou(boxes1, boxes2):
    """Element-wise GIoU of equally shaped box sets (== diagonal of the pairwise matrix)."""
    return _giou_from_broadcast(boxes1, boxes2)


def _assign_numpy(cost: np.ndarray, counts: np.ndarray) -> np.ndarray:
    cost = np.nan_to_num(cost, nan=1e6, posinf=1e6, neginf=-1e6)
    out = -np.ones(cost.shape[:2], dtype=np.int32)
    for b in range(cost.shape[0]):
        n = int(counts[b])
        if n == 0:
            continue
        rows, cols = linear_sum_assignment(cost[b, :, :n])
        out[b, rows] = cols
    return out


class HungarianMatcher:
    """cost = cost_cls * (-p[label]) + cost_bbox * L1 + cost_giou * (-GIoU)"""

    def __init__(self, cost_cls: float = 1.0, cost_bbox: float = 5.0, cost_giou: float = 2.0) -> None:
        self.cost_cls = cost_cls
        self.cost_bbox = cost_bbox
        self.cost_giou = cost_giou

    def cost_matrix(self, pred_logits, pred_boxes, gt_boxes, gt_labels):
        """(B, N_q, G) matching cost (no gradient)."""
        probs = tf.nn.softmax(tf.cast(pred_logits, tf.float32), axis=-1)             # (B, N, C+1)
        cls_cost = -tf.gather(probs, gt_labels, axis=2, batch_dims=1)                 # (B, N, G)

        l1_cost = tf.reduce_sum(
            tf.abs(pred_boxes[:, :, None, :] - gt_boxes[:, None, :, :]), axis=-1)     # (B, N, G)

        giou = generalized_box_iou(box_cxcywh_to_xyxy(pred_boxes), box_cxcywh_to_xyxy(gt_boxes))
        return self.cost_cls * cls_cost + self.cost_bbox * l1_cost + self.cost_giou * (-giou)

    def match(self, pred_logits, pred_boxes, targets: Dict[str, tf.Tensor]):
        gt_boxes, gt_labels, gt_counts = targets["boxes"], targets["labels"], targets["counts"]
        cost = tf.stop_gradient(self.cost_matrix(
            tf.stop_gradient(pred_logits), tf.stop_gradient(pred_boxes), gt_boxes, gt_labels))
        match = tf.numpy_function(_assign_numpy, [cost, tf.cast(gt_counts, tf.int32)], tf.int32)
        match.set_shape([None, pred_logits.shape[1]])
        return tf.stop_gradient(match)

    __call__ = match
