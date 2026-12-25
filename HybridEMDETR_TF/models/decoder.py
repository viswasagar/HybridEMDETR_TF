"""
4-layer cross-attention decoder for Hybrid EM-DETR (Keras).

Each decoder layer cross-attends to ONE feature scale:
  layer 0 -> S1 (40x40)   layer 1 -> S2 (20x20)   layer 2 -> S3 (10x10)   layer 3 -> S3* (5x5)
"""
import math
from typing import Dict

import tensorflow as tf
from tensorflow.keras import layers

from .common import layer_norm, sinusoidal_pe_2d


class DecoderLayer(layers.Layer):
    """self-attention (queries) -> cross-attention (queries <- memory) -> FFN, post-norm."""

    def __init__(self, hidden_dim=256, num_heads=8, ffn_dim=1024, dropout=0.1, **kwargs) -> None:
        super().__init__(**kwargs)
        key_dim = hidden_dim // num_heads
        self.self_attn = layers.MultiHeadAttention(num_heads, key_dim, dropout=dropout)
        self.norm1 = layer_norm()
        self.drop1 = layers.Dropout(dropout)

        self.cross_attn = layers.MultiHeadAttention(num_heads, key_dim, dropout=dropout)
        self.norm2 = layer_norm()
        self.drop2 = layers.Dropout(dropout)

        self.ffn_in = layers.Dense(ffn_dim, activation="gelu")
        self.ffn_drop = layers.Dropout(dropout)
        self.ffn_out = layers.Dense(hidden_dim)
        self.norm3 = layer_norm()
        self.drop3 = layers.Dropout(dropout)

    def call(self, queries, memory, query_pos, memory_pos, training=False):
        q_with_pos = queries + query_pos
        m_with_pos = memory + memory_pos

        # self-attention: query/key carry positions, value does not (as in DETR)
        sa = self.self_attn(query=q_with_pos, value=queries, key=q_with_pos, training=training)
        queries = self.norm1(queries + self.drop1(sa, training=training))

        ca = self.cross_attn(query=queries + query_pos, value=memory, key=m_with_pos, training=training)
        queries = self.norm2(queries + self.drop2(ca, training=training))

        ffn = self.ffn_out(self.ffn_drop(self.ffn_in(queries), training=training))
        return self.norm3(queries + self.drop3(ffn, training=training))


class HybridDecoder(layers.Layer):
    SCALE_KEYS = ["S1", "S2", "S3", "S3_star"]

    def __init__(self, num_layers=4, hidden_dim=256, num_heads=8, ffn_dim=1024,
                 dropout=0.1, **kwargs) -> None:
        super().__init__(**kwargs)
        assert num_layers == len(self.SCALE_KEYS), \
            f"num_layers must be {len(self.SCALE_KEYS)} to match scale keys"
        self.hidden_dim = hidden_dim
        self.dec_layers = [DecoderLayer(hidden_dim, num_heads, ffn_dim, dropout) for _ in range(num_layers)]

    @staticmethod
    def build_query_pos(reference_points, hidden_dim: int):
        """(B, N, 2) normalised (x, y) -> (B, N, hidden_dim) sinusoidal encoding (x first half, y second)."""
        reference_points = tf.cast(reference_points, tf.float32)    # Keras autocasts to fp16 under mixed precision
        dim_half = hidden_dim // 2
        div_term = tf.constant(
            [math.exp(i * (-math.log(10000.0) / dim_half)) for i in range(0, dim_half, 2)], tf.float32)
        x = reference_points[..., 0:1] * div_term          # (B, N, dim_half/2)
        y = reference_points[..., 1:2] * div_term

        def interleave(angle):                              # sin at even, cos at odd positions
            s = tf.stack([tf.sin(angle), tf.cos(angle)], axis=-1)    # (B, N, dim_half/2, 2)
            return tf.reshape(s, tf.concat([tf.shape(angle)[:-1], [dim_half]], 0))

        return tf.concat([interleave(x), interleave(y)], axis=-1)

    def call(self, queries, fused_features: Dict[str, tf.Tensor], reference_points, training=False):
        query_pos = tf.cast(self.build_query_pos(reference_points, self.hidden_dim), queries.dtype)

        for layer, key in zip(self.dec_layers, self.SCALE_KEYS):
            feat = fused_features[key]                                   # (B, H, W, C)
            H, W, C = feat.shape[1], feat.shape[2], feat.shape[3]
            memory = tf.reshape(feat, [-1, H * W, C])                    # (B, HW, C)
            mem_pe = tf.constant(sinusoidal_pe_2d(H, W, self.hidden_dim), dtype=memory.dtype)[None]
            queries = layer(queries, memory, query_pos, mem_pe, training=training)
        return queries
