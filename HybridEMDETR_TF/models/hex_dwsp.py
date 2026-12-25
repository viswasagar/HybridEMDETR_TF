"""
Hex-DWSP Module — receptive-field expansion for S3* (Keras, channels-last).

  input -> DW-sep conv -> Hex-Shift (x6) -> low-rank fusion (1536 -> 128 -> 256)
        -> DWSP pooling (3, 5, 7 average pools) -> merge -> residual add -> BN

Input / output: (B, H, W, channels), typically H = W = 5.
"""
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers

from .common import batch_norm, gelu


def _zero_pad_avg_pool(k: int) -> keras.Sequential:
    """
    Equivalent of torch.nn.AvgPool2d(k, stride=1, padding=k//2) with the default
    count_include_pad=True: zero-pad explicitly, then average with 'valid' padding.
    (Keras 'same' pooling would exclude the padding from the average — different result.)
    """
    return keras.Sequential([
        layers.ZeroPadding2D(k // 2),
        layers.AveragePooling2D(pool_size=k, strides=1, padding="valid"),
    ])


class HexDWSP(layers.Layer):
    # (row_offset, col_offset): right, upper-right, lower-right, left, upper-left, lower-left
    SHIFTS = [(0, +1), (-1, +1), (+1, +1), (0, -1), (-1, -1), (+1, -1)]

    def __init__(self, channels: int = 256, rank: int = 128, **kwargs) -> None:
        super().__init__(**kwargs)
        self.channels = channels

        self.dw_conv = layers.DepthwiseConv2D(3, padding="same", use_bias=False)
        self.pw_conv = layers.Conv2D(channels, 1, use_bias=False)
        self.dw_bn = batch_norm()
        self.dw_act = gelu()

        self.hex_fuse = keras.Sequential([
            layers.Conv2D(rank, 1, use_bias=False), batch_norm(), gelu(),
            layers.Conv2D(channels, 1, use_bias=False), batch_norm(), gelu(),
        ])

        self.pool3 = _zero_pad_avg_pool(3)
        self.pool5 = _zero_pad_avg_pool(5)
        self.pool7 = _zero_pad_avg_pool(7)
        self.pool_merge = keras.Sequential([
            layers.Conv2D(channels, 1, use_bias=False), batch_norm(), gelu(),
        ])
        self.out_norm = batch_norm()

    def _hex_shift(self, x):
        """(B, H, W, C) -> (B, H, W, 6C): six zero-padded directional shifts, concatenated."""
        H, W = x.shape[1], x.shape[2]
        out = []
        for dr, dc in self.SHIFTS:
            pad_l, pad_r = max(dc, 0), max(-dc, 0)
            pad_t, pad_b = max(dr, 0), max(-dr, 0)
            xp = tf.pad(x, [[0, 0], [pad_t, pad_b], [pad_l, pad_r], [0, 0]])
            out.append(xp[:, pad_b:pad_b + H, pad_r:pad_r + W, :])
        return tf.concat(out, axis=-1)

    def call(self, x, training=False):
        identity = x
        out = self.dw_act(self.dw_bn(self.pw_conv(self.dw_conv(x)), training=training))
        hex_out = self.hex_fuse(self._hex_shift(out), training=training)

        pooled = tf.concat([self.pool3(hex_out), self.pool5(hex_out), self.pool7(hex_out)], axis=-1)
        pool_out = self.pool_merge(pooled, training=training)

        return self.out_norm(pool_out + identity, training=training)
