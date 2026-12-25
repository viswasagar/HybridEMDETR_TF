"""
Evaluation script for Hybrid EM-DETR (TensorFlow).

Usage:
    python evaluate.py --config configs/base.yaml --checkpoint checkpoints/ablation_6_full/checkpoint_best
    python evaluate.py --config configs/base.yaml --checkpoint checkpoints/checkpoint_best --visualize --n_vis 20

`--checkpoint` is a checkpoint DIRECTORY written by train.py (model.weights.h5 + meta.json + ...).
"""
import os
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import io
import sys
import json
import argparse
import contextlib
from datetime import datetime

import numpy as np
import tensorflow as tf

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from data.iig_dataset import IIGDataset
from data.preprocess import load_dataset_stats, denormalize
from models import build_model
from utils.metrics import compute_coco_metrics, stratify_by_lcnr, format_metrics_table
from utils.visualization import save_detection_grid
from train import load_config, load_meta, load_model_weights, collect_predictions, setup_device


def count_parameters(model) -> int:
    return int(sum(np.prod(v.shape) for v in model.trainable_variables))


def compute_gflops(model, input_size=(1, 320, 320, 3)) -> float:
    """
    Forward-pass FLOPs (in GFLOPs) from the TensorFlow graph profiler: counts convolutions and
    matrix multiplications (which already includes the x2 for multiply+add).
    Returns -1.0 if the profiler is unavailable.  Not directly comparable with the thop numbers of
    the PyTorch version (different op coverage), so compare TF-to-TF.
    """
    try:
        from tensorflow.python.framework.convert_to_constants import convert_variables_to_constants_v2_as_graph
        fn = tf.function(lambda x: model(x, training=False)["pred_logits"])
        concrete = fn.get_concrete_function(tf.TensorSpec(input_size, tf.float32))
        _, graph_def = convert_variables_to_constants_v2_as_graph(concrete)
        with tf.Graph().as_default() as g:
            tf.graph_util.import_graph_def(graph_def, name="")
            opts = tf.compat.v1.profiler.ProfileOptionBuilder.float_operation()
            opts["output"] = "none"                              # don't print the per-op report
            with contextlib.redirect_stdout(io.StringIO()):      # the profiler prints a long report
                prof = tf.compat.v1.profiler.profile(
                    graph=g, run_meta=tf.compat.v1.RunMetadata(), cmd="op", options=opts)
        return round(prof.total_float_ops / 1e9, 2)
    except Exception:
        return -1.0


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate Hybrid EM-DETR (TensorFlow)")
    parser.add_argument("--config", default="configs/base.yaml")
    parser.add_argument("--checkpoint", required=True, help="Checkpoint directory.")
    parser.add_argument("--device", default="auto", choices=["auto", "gpu", "cuda", "cpu"])
    parser.add_argument("--visualize", action="store_true", help="Save detection visualization images.")
    parser.add_argument("--n_vis", type=int, default=16)
    parser.add_argument("--split", default="test", choices=["val", "test"])
    parser.add_argument("--score_threshold", type=float, default=0.01)
    args = parser.parse_args()

    setup_device("cpu" if args.device == "cpu" else "auto")

    cfg = load_config(args.config)
    print(f"Loading checkpoint: {args.checkpoint}")
    meta = load_meta(args.checkpoint)
    if "config" in meta:                      # keep the ablation flags the model was trained with
        cfg = meta["config"]
    d_cfg = cfg["dataset"]

    model = build_model(cfg)
    load_model_weights(model, args.checkpoint)

    n_params = count_parameters(model)
    gflops = compute_gflops(model)
    print(f"Parameters: {n_params:,}")
    print(f"GFLOPs:     {gflops}")

    stats_file = d_cfg.get("stats_file", "data/dataset_stats.json")
    if "dataset_mean" in meta:
        mean, std = meta["dataset_mean"], meta["dataset_std"]
    elif os.path.exists(stats_file):
        mean, std = load_dataset_stats(stats_file)
    else:
        mean, std = 128.0, 40.0

    ann_file = d_cfg["test_ann"] if args.split == "test" else d_cfg["train_ann"]
    dataset = IIGDataset(
        ann_file=ann_file, img_root=d_cfg["img_root"], lcnr_cache_file=d_cfg["lcnr_cache"],
        split=args.split, mean=mean, std=std, image_size=d_cfg.get("image_size", 320),
        val_split=d_cfg["val_split"], val_seed=d_cfg["val_seed"],
        feature_map_size=cfg["model"]["feature_map_size"], lcnr_tau=cfg["model"]["lcnr_tau"],
    )
    loader = dataset.as_tf_dataset(batch_size=4, shuffle=False, num_parallel_calls=2)

    print(f"Running inference on {len(dataset)} images...")
    predictions = collect_predictions(model, loader, score_threshold=args.score_threshold,
                                      category_id=dataset.category_id, image_size=dataset.image_size)
    print(f"Total predictions (score > {args.score_threshold}): {len(predictions)}")

    # Ground truth restricted to the evaluated split (for 'val' this is only the held-out images)
    gt_coco = dataset.coco_gt_dict()

    metrics = compute_coco_metrics(predictions, gt_coco)
    metrics["n_params"] = n_params
    metrics["gflops"] = gflops
    metrics["split"] = args.split
    metrics["checkpoint"] = args.checkpoint

    lcnr_cache = {}
    if os.path.exists(d_cfg["lcnr_cache"]):
        with open(d_cfg["lcnr_cache"]) as f:
            lcnr_cache = json.load(f)
    if lcnr_cache:
        metrics["stratified"] = stratify_by_lcnr(predictions, gt_coco, lcnr_cache)

    print("\n" + format_metrics_table(metrics))

    exp_name = meta.get("experiment_name", "eval")
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    out_dir = cfg["train"]["log_dir"]
    os.makedirs(out_dir, exist_ok=True)
    out_path = os.path.join(out_dir, f"eval_{exp_name}_{timestamp}.json")
    with open(out_path, "w") as f:
        json.dump(metrics, f, indent=2, default=str)
    print(f"\nResults saved -> {out_path}")

    if args.visualize and len(dataset) > 0:
        print(f"Saving {args.n_vis} visualization images...")
        S = dataset.image_size
        vis_dir = os.path.join(out_dir, "visualizations")
        os.makedirs(vis_dir, exist_ok=True)

        pred_by_id = {}
        for p in predictions:
            e = pred_by_id.setdefault(p["image_id"], {"boxes": [], "scores": []})
            x, y, bw, bh = p["bbox"]                     # original-image coordinates
            pad_top = (S - 240) / 2.0
            e["boxes"].append([(x + bw / 2) / S, (y + pad_top + bh / 2) / S, bw / S, bh / S])
            e["scores"].append(p["score"])

        n = min(args.n_vis, len(dataset))
        vis_images, vis_preds, vis_gts = [], [], []
        for i in range(n):
            sample = dataset.get_item(i)
            img_uint8 = denormalize(sample["image"][:, :, 0], mean, std)
            p = pred_by_id.get(sample["image_id"], {"boxes": [], "scores": []})
            vis_images.append(np.stack([img_uint8] * 3, axis=-1))
            vis_preds.append({"boxes": np.array(p["boxes"]), "scores": np.array(p["scores"])})
            vis_gts.append({"boxes": sample["boxes"]})

        grid_path = os.path.join(vis_dir, f"detections_{timestamp}.png")
        save_detection_grid(vis_images, vis_preds, vis_gts, grid_path, n=n)
        print(f"Visualization saved -> {grid_path}")


if __name__ == "__main__":
    main()
