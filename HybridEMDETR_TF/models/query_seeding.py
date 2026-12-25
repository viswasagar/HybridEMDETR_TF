"""
Foreground-aware query seeding (Keras).

The M highest weak-signal locations seed the reference points of M queries; the remaining
(N - M) queries keep learned reference points.  Content embeddings are learned for all N.
"""
from typing import Tuple

import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers


class ForegroundAwareQuerySeeding(layers.Layer):
    def __init__(self, num_queries: int = 100, num_seeded: int = 30,
                 hidden_dim: int = 256, finest_feat_size: int = 40, **kwargs) -> None:
        super().__init__(**kwargs)
        assert num_seeded <= num_queries, "num_seeded must be <= num_queries"
        self.num_queries = num_queries
        self.num_seeded = num_seeded
        self.num_learned = num_queries - num_seeded
        self.hidden_dim = hidden_dim
        self.finest_feat_size = finest_feat_size

    def build(self, input_shape=None):
        # nn.Embedding default init is N(0, 1)
        self.query_embed = self.add_weight(
            name="query_embed", shape=(self.num_queries, self.hidden_dim),
            initializer=keras.initializers.RandomNormal(0.0, 1.0), trainable=True)
        # reference points for the non-seeded queries: raw values ~U[0,1], passed through sigmoid
        self.learned_ref_points = self.add_weight(
            name="learned_ref_points", shape=(self.num_learned, 2),
            initializer=keras.initializers.RandomUniform(0.0, 1.0), trainable=True)
        super().build(input_shape)

    def call(self, weak_score_map) -> Tuple[tf.Tensor, tf.Tensor]:
        """
        weak_score_map: (B, h, w, 1) from LCNRHead.
        Returns: query_embeds (B, N, D), reference_points (B, N, 2) in [0, 1] (x, y).
        """
        weak = tf.cast(weak_score_map, tf.float32)
        B = tf.shape(weak)[0]
        F_ = self.finest_feat_size

        learned_ref = tf.sigmoid(tf.cast(self.learned_ref_points, tf.float32))        # (N-M, 2)
        learned_ref = tf.tile(learned_ref[None], [B, 1, 1])                           # (B, N-M, 2)

        if self.num_seeded > 0:
            score_fine = tf.image.resize(weak, (F_, F_), method="bilinear")           # (B, F, F, 1)
            score_flat = tf.reshape(score_fine, [B, F_ * F_])
            _, topk_idx = tf.math.top_k(score_flat, k=self.num_seeded)                # (B, M)

            rows = tf.cast(topk_idx // F_, tf.float32)
            cols = tf.cast(topk_idx % F_, tf.float32)
            seeded_ref = tf.stack([(cols + 0.5) / F_, (rows + 0.5) / F_], axis=-1)    # (B, M, 2)
            seeded_ref = tf.stop_gradient(seeded_ref)
            reference_points = tf.concat([seeded_ref, learned_ref], axis=1)
        else:
            reference_points = learned_ref

        q = tf.cast(self.query_embed, self.compute_dtype)
        query_embeds = tf.tile(q[None], [B, 1, 1])                                    # (B, N, D)
        return query_embeds, reference_points
