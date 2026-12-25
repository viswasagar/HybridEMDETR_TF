"""
Score-threshold sweep: how many predictions / what AP at very low score thresholds.
Usage: python tests/eval_thresholds.py --config configs/ablation_3_lcnr.yaml \
           --checkpoint checkpoints/ablation_3_lcnr/checkpoint_best
"""
import os, sys, argparse
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from models import build_model
from train import load_config, load_model_weights, collect_predictions
from data.iig_dataset import IIGDataset
from utils.metrics import compute_coco_metrics

ap = argparse.ArgumentParser()
ap.add_argument("--config", default="configs/ablation_3_lcnr.yaml")
ap.add_argument("--checkpoint", default="checkpoints/ablation_3_lcnr/checkpoint_best")
a = ap.parse_args()

cfg = load_config(a.config)
model = build_model(cfg)
load_model_weights(model, a.checkpoint)

d = cfg["dataset"]
ds = IIGDataset(ann_file=d["test_ann"], img_root=d["img_root"], lcnr_cache_file=d["lcnr_cache"],
                split="test", stats_file="data/dataset_stats.json")
loader = ds.as_tf_dataset(batch_size=8)
gt_coco = ds.coco_gt_dict()

print("Collecting raw model outputs on the test set (lowest threshold once, then filtering)...")
all_preds = collect_predictions(model, loader, score_threshold=0.00001, category_id=ds.category_id)
for thresh in [0.00001, 0.0001, 0.0005, 0.001, 0.005]:
    preds = [p for p in all_preds if p["score"] > thresh]
    m = compute_coco_metrics(preds, gt_coco)
    print(f"Thresh={thresh:7f} | AP={m['AP']:.4f} | AP50={m['AP50']:.4f} | AP75={m['AP75']:.4f} | n_preds={len(preds)}")
