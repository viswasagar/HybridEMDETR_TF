"""
Round-trip test of the box coordinate pipeline.

A fake "model" that outputs the ground-truth boxes (with score 1) is pushed through the real
dataset -> collect_predictions -> COCO evaluation path.  If letterbox padding, normalisation and
the inverse transform are consistent, AP must be ~1.0.

    python tests/test_postprocess.py --config <config with dataset paths>
"""
import os, sys, argparse
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
import tensorflow as tf
from data.iig_dataset import IIGDataset
from train import load_config, collect_predictions
from utils.metrics import compute_coco_metrics

ap = argparse.ArgumentParser()
ap.add_argument("--config", required=True)
cfg = load_config(ap.parse_args().config)
d = cfg["dataset"]

ds = IIGDataset(d["test_ann"], d["img_root"], d["lcnr_cache"], split="test", stats_file=d["stats_file"])
loader = ds.as_tf_dataset(batch_size=4, shuffle=False, num_parallel_calls=1)
batches = list(loader)                          # deterministic order (no shuffle, no augmentation on test)


class FakeModel:
    """Returns the ground-truth boxes of the next batch as predictions."""
    def __init__(self): self.i = 0
    def __call__(self, images, training=False):
        b = batches[self.i]; self.i += 1
        G = b["gt_boxes"].shape[1]
        valid = tf.sequence_mask(b["gt_counts"], G)
        logits = tf.where(valid[..., None], tf.constant([20.0, -20.0]), tf.constant([-20.0, 20.0]))
        return {"pred_logits": logits, "pred_boxes": b["gt_boxes"]}


# make_infer_fn wraps the model in tf.function; Python state (self.i) needs eager execution
tf.config.run_functions_eagerly(True)
preds = collect_predictions(FakeModel(), loader, score_threshold=0.5, category_id=ds.category_id,
                            image_size=ds.image_size, show_progress=False)
m = compute_coco_metrics(preds, ds.coco_gt_dict())
n_gt = len(ds.coco_gt_dict()["annotations"])
print(f"GT boxes: {n_gt} | predictions: {len(preds)} | AP={m['AP']:.4f} AP50={m['AP50']:.4f} AP75={m['AP75']:.4f}")
ok = len(preds) == n_gt and m["AP"] > 0.99
print("PASS" if ok else "FAIL")
sys.exit(0 if ok else 1)
