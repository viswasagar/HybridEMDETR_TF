"""
Shape verification for Hybrid EM-DETR modules (TensorFlow, channels-last).

Runs a dummy forward pass through every module, then builds all six ablation variants and checks
that EVERY trainable variable receives a gradient.  Exits with code 1 if anything fails.

    python tests/test_shapes.py
"""
import os, sys, glob
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import tensorflow as tf

B, C = 2, 256
failures = []


def check(name, got, expected):
    ok = got == expected
    print(f"  [{'PASS' if ok else 'FAIL'}]  {name:45s}  got={got}  expected={expected}")
    if not ok:
        failures.append(name)


print(f"\n{'='*65}\n  Hybrid EM-DETR Shape Tests  [TF {tf.__version__}, "
      f"GPUs={len(tf.config.list_physical_devices('GPU'))}]\n{'='*65}\n")

print("1. ResNetBackbone")
from models.backbone import ResNetBackbone
backbone = ResNetBackbone(hidden_dim=256, pretrained=False)
x = tf.random.normal((B, 320, 320, 3))
feats = backbone(x, training=False)
check("S1 shape", tuple(feats["S1"].shape), (B, 40, 40, 256))
check("S2 shape", tuple(feats["S2"].shape), (B, 20, 20, 256))
check("S3 shape", tuple(feats["S3"].shape), (B, 10, 10, 256))
check("S3_star shape", tuple(feats["S3_star"].shape), (B, 5, 5, 256))

print("\n2. HexDWSP")
from models.hex_dwsp import HexDWSP
out = HexDWSP(256, 128)(feats["S3_star"], training=False)
check("HexDWSP output shape", tuple(out.shape), (B, 5, 5, 256))

print("\n3. SingleLayerEncoder")
from models.encoder import SingleLayerEncoder
enc_out = SingleLayerEncoder(256, 8)(out, training=False)
check("Encoder output shape", tuple(enc_out.shape), (B, 5, 5, 256))

print("\n4. LCNRHead + FeatureBoosting")
from models.lcnr_head import LCNRHead, FeatureBoosting
weak = LCNRHead(256)(enc_out)
boosted = FeatureBoosting(1.0)(enc_out, weak)
w = weak.numpy()
check("LCNR head output shape", tuple(weak.shape), (B, 5, 5, 1))
check("Weak map range [0,1]", bool((w >= 0).all() and (w <= 1).all()), True)
check("FeatureBoosting output", tuple(boosted.shape), (B, 5, 5, 256))

print("\n5. UMFF")
from models.umff import UMFF
fused = UMFF(256)(feats["S1"], feats["S2"], feats["S3"], boosted, training=False)
check("UMFF S1", tuple(fused["S1"].shape), (B, 40, 40, 256))
check("UMFF S2", tuple(fused["S2"].shape), (B, 20, 20, 256))
check("UMFF S3", tuple(fused["S3"].shape), (B, 10, 10, 256))
check("UMFF S3_star", tuple(fused["S3_star"].shape), (B, 5, 5, 256))

print("\n6. SCAsmSuppression")
from models.scasm_suppression import SCAsmSuppression
supp = SCAsmSuppression(0.5, 0.9)(fused, weak)
for k, s in [("S1", 40), ("S2", 20), ("S3", 10), ("S3_star", 5)]:
    check(f"SCASM {k}", tuple(supp[k].shape), (B, s, s, 256))
kept = float((tf.reduce_sum(tf.abs(supp["S1"]), axis=[1, 2]) > 0).numpy().mean())
check("SCASM keeps 50%-90% of channels", 0.45 <= kept <= 0.95, True)

print("\n7. ForegroundAwareQuerySeeding")
from models.query_seeding import ForegroundAwareQuerySeeding
q, ref = ForegroundAwareQuerySeeding(100, 30, 256, 40)(weak)
check("Query embeds shape", tuple(q.shape), (B, 100, 256))
check("Reference points shape", tuple(ref.shape), (B, 100, 2))
r = ref.numpy()
check("Ref pts range [0,1]", bool((r >= 0).all() and (r <= 1).all()), True)

print("\n8. HybridDecoder")
from models.decoder import HybridDecoder
refined = HybridDecoder(4, 256, 8)(q, supp, ref, training=False)
check("Decoder output shape", tuple(refined.shape), (B, 100, 256))

print("\n9. Full HybridEMDETR (all modules) + gradient coverage over all ablations")
import yaml
from train import load_config
from models import HybridEMDETR
imgs = tf.random.normal((B, 320, 320, 3))
lcnr = tf.random.uniform((B, 5, 5, 1))

cfg_files = sorted(glob.glob(os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                                            "configs", "ablation_*.yaml")))
for path in cfg_files:
    name = os.path.basename(path)[:-5]
    cfg = load_config(path)
    cfg["model"]["pretrained_backbone"] = False
    cfg["model"]["freeze_backbone_layers"] = 0
    model = HybridEMDETR(cfg)
    with tf.GradientTape() as tape:
        o = model(imgs, lcnr, training=True)
        loss = tf.reduce_sum(o["pred_logits"]) + tf.reduce_sum(o["pred_boxes"]) + o["lcnr_loss"]
        if o["preaux_logits"] is not None:
            loss += tf.reduce_sum(o["preaux_logits"]) + tf.reduce_sum(o["preaux_boxes"])
    grads = tape.gradient(loss, model.trainable_variables)
    dead = [v.path for g, v in zip(grads, model.trainable_variables) if g is None]
    print(f"  {name}")
    check("  pred_logits / pred_boxes", (tuple(o["pred_logits"].shape), tuple(o["pred_boxes"].shape)),
          ((B, 100, 2), (B, 100, 4)))
    check("  weak_score_map", tuple(o["weak_score_map"].shape), (B, 5, 5, 1))
    check("  preaux present iff enabled", o["preaux_logits"] is not None, model.use_preaux_loss)
    check("  boxes in (0,1)", bool((o["pred_boxes"].numpy() >= 0).all() and (o["pred_boxes"].numpy() <= 1).all()), True)
    check("  variables without gradient", dead, [])

print(f"\n{'='*65}")
if failures:
    print(f"  RESULT: {len(failures)} test(s) FAILED: {failures}")
    sys.exit(1)
print("  RESULT: ALL TESTS PASSED [OK]")
sys.exit(0)
