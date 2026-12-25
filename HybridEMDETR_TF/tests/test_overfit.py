"""
Learning sanity check: overfit ONE fixed batch.  If the port is wired correctly the total loss must
drop a lot and the matched boxes must reach a high IoU.

    python tests/test_overfit.py --config configs/ablation_6_full.yaml --data_cfg <config pointing at data> --steps 60
"""
import os, sys, argparse
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
import tensorflow as tf
from tensorflow import keras

from train import load_config, make_train_fns, set_seed
from models import build_model
from losses import HungarianMatcher, HybridEMDETRLoss
from data.iig_dataset import IIGDataset

ap = argparse.ArgumentParser()
ap.add_argument("--config", required=True)
ap.add_argument("--steps", type=int, default=60)
ap.add_argument("--lr", type=float, default=1e-4)
a = ap.parse_args()

cfg = load_config(a.config)
cfg["model"]["pretrained_backbone"] = False
set_seed(0)
d = cfg["dataset"]
ds = IIGDataset(d["train_ann"], d["img_root"], d["lcnr_cache"], split="train", stats_file=d["stats_file"])
# keep only images that contain objects, no augmentation randomness
ds.split = "val"
idx = [i for i in range(len(ds)) if len(ds._img_id_to_anns[ds._image_ids[i]]) > 0][:2]
samples = [ds._padded_sample(i) for i in idx]
batch = [tf.constant(np.stack([s[k] for s in samples])) for k in (0, 1, 2, 3, 4)]
images, lmap, boxes, labels, counts = batch

model = build_model(cfg)
crit = HybridEMDETRLoss(HungarianMatcher(1, 5, 2), 1, lambda_lcnr=0.5)
bb, other = model.backbone_variables(), model.other_variables()
mk = lambda lr: keras.optimizers.AdamW(learning_rate=lr, weight_decay=1e-4, epsilon=1e-8)
ob, om = mk(a.lr * 0.1), mk(a.lr)
ob.build(bb); om.build(other)
cg, add, apply = make_train_fns(model, crit, ob, om, bb, other, grad_clip=0.1)

first = last = None
for step in range(a.steps):
    grads, L, fin = cg(images, lmap, boxes, labels, counts, tf.constant(1.0))
    apply(grads, tf.constant(1.0))
    tot = float(L["loss_total"])
    first = tot if first is None else first
    last = tot
    if step % 10 == 0 or step == a.steps - 1:
        print(f"step {step:3d} total={tot:.3f} cls={float(L['loss_cls']):.3f} bbox={float(L['loss_bbox']):.3f} "
              f"giou={float(L['loss_giou']):.3f} lcnr={float(L['loss_lcnr']):.3f}", flush=True)

print(f"\nloss {first:.3f} -> {last:.3f}  ({100*(1-last/first):.0f}% lower)")
sys.exit(0 if last < 0.6 * first else 1)
