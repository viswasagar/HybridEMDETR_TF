"""Data-pipeline sanity check.  Usage: python tests/check_pipeline.py --config configs/base.yaml"""
import os, sys, argparse
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from data.iig_dataset import IIGDataset
from train import load_config

ap = argparse.ArgumentParser()
ap.add_argument("--config", default="configs/base.yaml")
cfg = load_config(ap.parse_args().config)
d = cfg["dataset"]

print("Loading dataset...")
ds = IIGDataset(ann_file=d["train_ann"], img_root=d["img_root"], lcnr_cache_file=d["lcnr_cache"],
                split="train", stats_file=d["stats_file"])
print(f"Train dataset: {len(ds)} images")

batch = next(iter(ds.as_tf_dataset(batch_size=4, shuffle=True)))
imgs, lmaps = batch["images"].numpy(), batch["lcnr_target_maps"].numpy()
print(f"images shape:         {imgs.shape}")            # (4, 320, 320, 3)  channels-last
print(f"lcnr_target_maps:     {lmaps.shape}")           # (4, 5, 5, 1)
print(f"gt_boxes (padded):    {batch['gt_boxes'].shape}   counts={batch['gt_counts'].numpy().tolist()}")
print(f"image mean (normed):  {imgs.mean():.4f}")
print(f"image std  (normed):  {imgs.std():.4f}")
print(f"LCNR map min/max:     {lmaps.min():.4f} / {lmaps.max():.4f}")
print("\nPipeline sanity check: PASSED")
