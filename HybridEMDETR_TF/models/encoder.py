"""
Single-layer self-attention encoder for Hybrid EM-DETR (Keras).

Applied to S3* after Hex-DWSP: (B, 5, 5, 256) -> flatten -> attend -> reshape.
Uses 2D sinusoidal positional encoding over the (H, W) grid.  Post-norm layout.
"""
import tensorflow as tf
from tensorflow.keras import layers

from .common import layer_norm, sinusoidal_pe_2d


class SingleLayerEncoder(layers.Layer):
    def __init__(self, hidden_dim: int = 256, num_heads: int = 8,
                 ffn_dim: int = 1024, dropout: float = 0.1, **kwargs) -> None:
        super().__init__(**kwargs)
        self.hidden_dim = hidden_dim
        self.self_attn = layers.MultiHeadAttention(
            num_heads=num_heads, key_dim=hidden_dim // num_heads, dropout=dropout)
        self.norm1 = layer_norm()
        self.drop1 = layers.Dropout(dropout)

        self.ffn_in = layers.Dense(ffn_dim, activation="gelu")
        self.ffn_drop = layers.Dropout(dropout)
        self.ffn_out = layers.Dense(hidden_dim)
        self.norm2 = layer_norm()
        self.drop2 = layers.Dropout(dropout)

    def call(self, x, training=False):
        """x: (B, H, W, C) -> (B, H, W, C)"""
        H, W, C = x.shape[1], x.shape[2], x.shape[3]
        seq = tf.reshape(x, [-1, H * W, C])                               # (B, HW, C)
        pe = tf.constant(sinusoidal_pe_2d(H, W, self.hidden_dim), dtype=seq.dtype)
        seq = seq + pe[None]

        attn = self.self_attn(query=seq, value=seq, key=seq, training=training)
        seq = self.norm1(seq + self.drop1(attn, training=training))

        ffn = self.ffn_out(self.ffn_drop(self.ffn_in(seq), training=training))
        seq = self.norm2(seq + self.drop2(ffn, training=training))

        return tf.reshape(seq, [-1, H, W, C])
