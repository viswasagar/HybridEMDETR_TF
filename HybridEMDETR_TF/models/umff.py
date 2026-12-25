"""
UMFF — Unified Multi-scale Feature Fusion (reverse, deep-to-shallow), Keras.

    S3*_enh -> up 2x -> fuse with S3 -> S3_fused
    S3_fused -> up 2x -> fuse with S2 -> S2_fused
    S2_fused -> up 2x -> fuse with S1 -> S1_fused
    S3* is passed through unchanged.
"""
from typing import Dict

import tensorflow as tf
from tensorflow.keras import layers

from .common import conv1x1_bn_act


def upsample_to(src, target):
    """Bilinear resize (half-pixel centres == align_corners=False) to target's H, W."""
    return tf.image.resize(src, (target.shape[1], target.shape[2]), method="bilinear")


class UMFF(layers.Layer):
    def __init__(self, hidden_dim: int = 256, **kwargs) -> None:
        super().__init__(**kwargs)
        self.fuse_s3 = conv1x1_bn_act(hidden_dim, "relu")
        self.fuse_s2 = conv1x1_bn_act(hidden_dim, "relu")
        self.fuse_s1 = conv1x1_bn_act(hidden_dim, "relu")

    def call(self, S1, S2, S3, S3_star_enh, training=False) -> Dict[str, tf.Tensor]:
        up = tf.cast(upsample_to(S3_star_enh, S3), S3.dtype)
        S3_fused = self.fuse_s3(tf.concat([up, S3], -1), training=training)

        up = tf.cast(upsample_to(S3_fused, S2), S2.dtype)
        S2_fused = self.fuse_s2(tf.concat([up, S2], -1), training=training)

        up = tf.cast(upsample_to(S2_fused, S1), S1.dtype)
        S1_fused = self.fuse_s1(tf.concat([up, S1], -1), training=training)

        return {"S1": S1_fused, "S2": S2_fused, "S3": S3_fused, "S3_star": S3_star_enh}
