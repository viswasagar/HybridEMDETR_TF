"""
HybridEMDETRLoss — combined training loss (TensorFlow).

    L_total = lambda_cls * L_cls (CE: matched -> class, unmatched -> background)
            + lambda_bbox * L_bbox (L1, matched pairs)
            + lambda_giou * L_giou (1 - GIoU, matched pairs)
            + lambda_preaux * L_preaux (same three terms on the pre-decoder predictions,
                                        using the final predictions' Hungarian assignment)
            + lambda_lcnr * L_lcnr (MSE, computed inside the model)

Everything is vectorised over the batch using the padded-target format from matcher.py.
"""
from typing import Dict

import tensorflow as tf

from .matcher import HungarianMatcher, box_cxcywh_to_xyxy, paired_giou


class HybridEMDETRLoss:
    def __init__(self, matcher: HungarianMatcher, num_classes: int = 1,
                 lambda_lcnr: float = 0.5, lambda_cls: float = 1.0, lambda_bbox: float = 1.0,
                 lambda_giou: float = 1.0, lambda_preaux: float = 1.0) -> None:
        self.matcher = matcher
        self.num_classes = num_classes
        self.lambda_lcnr = lambda_lcnr
        self.lambda_cls = lambda_cls
        self.lambda_bbox = lambda_bbox
        self.lambda_giou = lambda_giou
        self.lambda_preaux = lambda_preaux
        self.bg_class = num_classes          # background = last logit

    @staticmethod
    def _gather_matched(gt, match):
        """gt (B, G, ...) , match (B, N) with -1 = unmatched -> (valid (B,N) bool, gathered (B,N,...))."""
        valid = match >= 0
        return valid, tf.gather(gt, tf.maximum(match, 0), batch_dims=1)

    def loss_cls(self, pred_logits, targets, match):
        valid, matched_labels = self._gather_matched(targets["labels"], match)
        target_classes = tf.where(valid, matched_labels, tf.fill(tf.shape(match), self.bg_class))
        ce = tf.nn.sparse_softmax_cross_entropy_with_logits(
            labels=target_classes, logits=tf.cast(pred_logits, tf.float32))
        return tf.reduce_mean(ce)            # mean over all B * N_q predictions

    def loss_bbox(self, pred_boxes, targets, match):
        valid, gt = self._gather_matched(targets["boxes"], match)
        w = tf.cast(valid, tf.float32)
        n_pairs = tf.maximum(tf.reduce_sum(w), 1.0)
        return tf.reduce_sum(tf.abs(pred_boxes - gt) * w[..., None]) / n_pairs

    def loss_giou(self, pred_boxes, targets, match):
        valid, gt = self._gather_matched(targets["boxes"], match)
        w = tf.cast(valid, tf.float32)
        n_pairs = tf.maximum(tf.reduce_sum(w), 1.0)
        giou = paired_giou(box_cxcywh_to_xyxy(pred_boxes), box_cxcywh_to_xyxy(gt))   # (B, N)
        return tf.reduce_sum((1.0 - giou) * w) / n_pairs

    def __call__(self, outputs: Dict, targets: Dict[str, tf.Tensor]) -> Dict[str, tf.Tensor]:
        pred_logits = tf.cast(outputs["pred_logits"], tf.float32)
        pred_boxes = tf.cast(outputs["pred_boxes"], tf.float32)

        match = self.matcher.match(pred_logits, pred_boxes, targets)

        l_cls = self.loss_cls(pred_logits, targets, match)
        l_bbox = self.loss_bbox(pred_boxes, targets, match)
        l_giou = self.loss_giou(pred_boxes, targets, match)

        l_preaux = tf.constant(0.0, tf.float32)
        if outputs.get("preaux_logits") is not None:
            l_preaux = (
                self.lambda_cls * self.loss_cls(outputs["preaux_logits"], targets, match)
                + self.lambda_bbox * self.loss_bbox(outputs["preaux_boxes"], targets, match)
                + self.lambda_giou * self.loss_giou(outputs["preaux_boxes"], targets, match)
            )

        l_lcnr = tf.cast(outputs.get("lcnr_loss", 0.0), tf.float32)

        total = (self.lambda_cls * l_cls + self.lambda_bbox * l_bbox + self.lambda_giou * l_giou
                 + self.lambda_preaux * l_preaux + self.lambda_lcnr * l_lcnr)

        return {"loss_total": total, "loss_cls": l_cls, "loss_bbox": l_bbox,
                "loss_giou": l_giou, "loss_preaux": l_preaux, "loss_lcnr": l_lcnr}
