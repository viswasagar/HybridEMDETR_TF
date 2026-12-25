"""
LCNR-Guided Weak-Signal Head + Feature Boosting (Keras).

Head: Conv1x1(256->64) + GELU + Conv1x1(64->1) + Sigmoid -> (B, H, W, 1) weak-signal scores.
Loss: MSE against the precomputed LCNR target map  target = exp(-LCNR / tau).
Boost: enhanced = feature * (1 + alpha * weak_score_map)
"""
import tensorflow as tf
from tensorflow.keras import layers

from .common import gelu


class LCNRHead(layers.Layer):
    def __init__(self, hidden_dim: int = 256, mid_dim: int = 64, **kwargs) -> None:
        super().__init__(**kwargs)
        self.conv1 = layers.Conv2D(mid_dim, 1, use_bias=True)
        self.act = gelu()
        self.conv2 = layers.Conv2D(1, 1, use_bias=True)

    def call(self, x, training=False):
        """x: (B, H, W, C) -> (B, H, W, 1), values in (0, 1)."""
        return tf.sigmoid(self.conv2(self.act(self.conv1(x))))

    @staticmethod
    def compute_loss(pred_map, target_map):
        """Scalar MSE over all cells and batch items."""
        pred = tf.cast(pred_map, tf.float32)
        return tf.reduce_mean(tf.square(pred - tf.cast(target_map, tf.float32)))


class FeatureBoosting(layers.Layer):
    def __init__(self, alpha: float = 1.0, **kwargs) -> None:
        super().__init__(**kwargs)
        self.alpha = alpha

    def call(self, feature, weak_score_map):
        """feature (B,H,W,C), weak_score_map (B,H,W,1) -> (B,H,W,C)."""
        return feature * (1.0 + self.alpha * tf.cast(weak_score_map, feature.dtype))
