"""
SCASM-style adaptive channel suppression (Keras).

The channel retention ratio is computed per image from the mean predicted weak-signal score:
    rho = rho_min + (rho_max - rho_min) * avg_weak_score
For each feature map, the top round(rho*C) channels (by mean |activation|) are kept and the
rest are zeroed.  Fully vectorised (no Python loop over the batch), so it runs inside tf.function.
"""
from typing import Dict

import tensorflow as tf
from tensorflow.keras import layers


class SCAsmSuppression(layers.Layer):
    def __init__(self, rho_min: float = 0.5, rho_max: float = 0.9, **kwargs) -> None:
        super().__init__(**kwargs)
        assert 0.0 < rho_min <= rho_max <= 1.0, "rho_min and rho_max must be in (0, 1]"
        self.rho_min = rho_min
        self.rho_max = rho_max

    def _adaptive_rho(self, avg_weak_score):
        return self.rho_min + (self.rho_max - self.rho_min) * avg_weak_score

    def _suppress(self, feature, rho):
        """feature: (B, H, W, C); rho: (B,) retention fraction per image."""
        C = feature.shape[-1]
        importance = tf.reduce_mean(tf.abs(tf.cast(feature, tf.float32)), axis=[1, 2])   # (B, C)

        # number of channels to keep; tf.round is round-half-to-even, same as Python round()
        k = tf.maximum(1, tf.cast(tf.round(rho * float(C)), tf.int32))                   # (B,)

        order = tf.argsort(importance, axis=-1, direction="DESCENDING", stable=True)     # most important first
        ranks = tf.argsort(order, axis=-1)                                                # rank of each channel
        mask = tf.cast(ranks < k[:, None], feature.dtype)                                 # (B, C) 1=keep
        mask = tf.stop_gradient(mask)
        return feature * mask[:, None, None, :]

    def call(self, features: Dict[str, tf.Tensor], weak_score_map) -> Dict[str, tf.Tensor]:
        avg_weak = tf.reduce_mean(tf.cast(weak_score_map, tf.float32), axis=[1, 2, 3])    # (B,)
        rho = self._adaptive_rho(avg_weak)
        return {key: self._suppress(feat, rho) for key, feat in features.items()}
