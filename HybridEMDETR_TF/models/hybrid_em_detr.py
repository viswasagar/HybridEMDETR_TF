"""
HybridEMDETR — full model assembly (TensorFlow / Keras).

Forward order:
  1 ResNetBackbone -> S1,S2,S3,S3*     2 HexDWSP on S3*        3 SingleLayerEncoder on S3*
  4 LCNRHead -> weak map               5 FeatureBoosting       6 UMFF reverse fusion
  7 SCASM suppression                  8 Query seeding         9 Pre-auxiliary heads
 10 HybridDecoder                     11 class + box heads

Images are channels-last: (B, 320, 320, 3).  lcnr_target_map: (B, 5, 5, 1).
"""
from typing import Dict, Optional

import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers

from .backbone import ResNetBackbone
from .hex_dwsp import HexDWSP
from .encoder import SingleLayerEncoder
from .lcnr_head import LCNRHead, FeatureBoosting
from .umff import UMFF
from .scasm_suppression import SCAsmSuppression
from .query_seeding import ForegroundAwareQuerySeeding
from .decoder import HybridDecoder


class MLP(layers.Layer):
    """Fully-connected MLP (ReLU between layers); last Dense bias init is configurable."""

    def __init__(self, hidden_dim: int, output_dim: int, num_layers: int,
                 last_bias_init: float = 0.0, **kwargs) -> None:
        super().__init__(**kwargs)
        self.fcs = []
        for i in range(num_layers):
            last = i == num_layers - 1
            self.fcs.append(layers.Dense(
                output_dim if last else hidden_dim,
                bias_initializer=keras.initializers.Constant(last_bias_init) if last else "zeros"))

    def call(self, x):
        for i, fc in enumerate(self.fcs):
            x = fc(x)
            if i < len(self.fcs) - 1:
                x = tf.nn.relu(x)
        return x


class HybridEMDETR(keras.Model):
    def __init__(self, config: Dict, **kwargs) -> None:
        super().__init__(**kwargs)
        m_cfg = config["model"]
        a_cfg = config.get("ablation", {})

        hidden_dim = m_cfg["hidden_dim"]
        num_queries = m_cfg["num_queries"]
        num_seeded = m_cfg["num_seeded_queries"]
        num_heads = m_cfg["num_heads"]
        ffn_dim = m_cfg["ffn_dim"]
        dropout = m_cfg["dropout"]
        num_classes = config["dataset"]["num_classes"]
        image_size = config["dataset"].get("image_size", 320)

        self.use_hex_dwsp = a_cfg.get("use_hex_dwsp", True)
        self.use_lcnr_head = a_cfg.get("use_lcnr_head", True)
        self.use_feature_boosting = a_cfg.get("use_feature_boosting", True)
        self.use_adaptive_suppression = a_cfg.get("use_adaptive_suppression", True)
        self.use_query_seeding = a_cfg.get("use_query_seeding", True)
        self.use_preaux_loss = a_cfg.get("use_preaux_loss", True)

        self.backbone = ResNetBackbone(
            hidden_dim=hidden_dim,
            pretrained=m_cfg.get("pretrained_backbone", True),
            freeze_layers=m_cfg.get("freeze_backbone_layers", 2),
            image_size=image_size,
            input_scale=m_cfg.get("backbone_input_scale", 57.63),
        )
        if self.use_hex_dwsp:
            self.hex_dwsp = HexDWSP(channels=hidden_dim, rank=m_cfg.get("hex_dwsp_rank", 128))

        self.encoder = SingleLayerEncoder(hidden_dim, num_heads, ffn_dim, dropout)

        if self.use_lcnr_head:
            self.lcnr_head = LCNRHead(hidden_dim=hidden_dim)
        if self.use_feature_boosting:
            self.feature_boosting = FeatureBoosting(alpha=m_cfg.get("alpha", 1.0))

        self.umff = UMFF(hidden_dim=hidden_dim)

        if self.use_adaptive_suppression:
            self.scasm = SCAsmSuppression(m_cfg.get("rho_min", 0.5), m_cfg.get("rho_max", 0.9))

        self.query_seeding = ForegroundAwareQuerySeeding(
            num_queries=num_queries,
            num_seeded=num_seeded if self.use_query_seeding else 0,
            hidden_dim=hidden_dim,
            finest_feat_size=image_size // 8,      # S1 size: 40 for 320x320 input
        )
        self.decoder = HybridDecoder(m_cfg["num_decoder_layers"], hidden_dim, num_heads, ffn_dim, dropout)

        # prediction heads (+1 = "no object" class); box head's last bias starts at 0.5
        self.class_head = layers.Dense(num_classes + 1, kernel_initializer="glorot_uniform",
                                       bias_initializer="zeros")
        self.box_head = MLP(hidden_dim, 4, num_layers=3, last_bias_init=0.5)

        if self.use_preaux_loss:
            self.preaux_class_head = layers.Dense(num_classes + 1)
            self.preaux_box_head = MLP(hidden_dim, 4, num_layers=3)

    # ── parameter groups (for the two learning rates) ─────────────────────
    def backbone_variables(self):
        return self.backbone.backbone_variables()

    def other_variables(self):
        bb = {id(v) for v in self.backbone_variables()}
        return [v for v in self.trainable_variables if id(v) not in bb]

    # ── forward ───────────────────────────────────────────────────────────
    def call(self, images, lcnr_target_map=None, training=False) -> Dict:
        feats = self.backbone(images, training=training)
        S1, S2, S3, S3star = feats["S1"], feats["S2"], feats["S3"], feats["S3_star"]

        if self.use_hex_dwsp:
            S3star = self.hex_dwsp(S3star, training=training)

        S3star_enc = self.encoder(S3star, training=training)                  # (B, 5, 5, 256)

        lcnr_loss = tf.constant(0.0, tf.float32)
        if self.use_lcnr_head:
            weak_score_map = self.lcnr_head(S3star_enc, training=training)    # (B, 5, 5, 1)
            if lcnr_target_map is not None:
                lcnr_loss = LCNRHead.compute_loss(weak_score_map, lcnr_target_map)
        else:
            shp = tf.shape(S3star_enc)
            weak_score_map = tf.fill([shp[0], S3star_enc.shape[1], S3star_enc.shape[2], 1],
                                     tf.constant(0.5, S3star_enc.dtype))

        if self.use_feature_boosting and self.use_lcnr_head:
            S3star_enh = self.feature_boosting(S3star_enc, weak_score_map)
        else:
            S3star_enh = S3star_enc

        fused = self.umff(S1, S2, S3, S3star_enh, training=training)

        if self.use_adaptive_suppression:
            fused = self.scasm(fused, weak_score_map)

        query_embeds, reference_points = self.query_seeding(weak_score_map)

        preaux_logits = preaux_boxes = None
        if self.use_preaux_loss:
            preaux_logits = tf.cast(self.preaux_class_head(query_embeds), tf.float32)
            preaux_boxes = tf.cast(tf.sigmoid(self.preaux_box_head(query_embeds)), tf.float32)

        refined = self.decoder(query_embeds, fused, reference_points, training=training)

        pred_logits = tf.cast(self.class_head(refined), tf.float32)
        pred_boxes = tf.cast(tf.sigmoid(self.box_head(refined)), tf.float32)

        return {
            "pred_logits": pred_logits,                      # (B, N, C+1)
            "pred_boxes": pred_boxes,                        # (B, N, 4) sigmoid-normalised cxcywh
            "weak_score_map": tf.cast(weak_score_map, tf.float32),
            "preaux_logits": preaux_logits,
            "preaux_boxes": preaux_boxes,
            "lcnr_loss": lcnr_loss,
        }


def build_model(config: Dict) -> HybridEMDETR:
    """Construct the model and create all weights with one dummy forward pass."""
    model = HybridEMDETR(config)
    size = config["dataset"].get("image_size", 320)
    model(tf.zeros((1, size, size, 3)), training=False)
    return model
