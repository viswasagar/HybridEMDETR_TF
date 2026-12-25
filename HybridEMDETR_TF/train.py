"""
Training script for Hybrid EM-DETR — Infrared Gas Leak Detection (TensorFlow / Keras).

Usage:
    # Fresh training
    python train.py --config configs/base.yaml
    # Resume from a checkpoint directory
    python train.py --config configs/base.yaml --resume checkpoints/checkpoint_latest
    # Run a specific ablation
    python train.py --config configs/ablation_1_baseline.yaml
    # Quick smoke test (2 epochs, 5 batches each, validate every epoch)
    python train.py --config configs/base.yaml --epochs 2 --debug_batches 5

NOTE: the original archive only contained the compiled train.cpython-312.pyc, not train.py.
This file is a re-implementation that follows the same structure (config loader, warm-up + cosine
schedule, two learning-rate groups, gradient accumulation + clipping, periodic validation with COCO AP,
latest/periodic/best checkpoints, resume).
"""
import os
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import sys
import json
import math
import random
import argparse
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import yaml
import tensorflow as tf
from tensorflow import keras
from tqdm import tqdm

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from data.iig_dataset import IIGDataset
from data.preprocess import compute_dataset_stats, load_dataset_stats
from models import build_model
from losses import HungarianMatcher, HybridEMDETRLoss
from utils.logger import Logger
from utils.metrics import compute_coco_metrics, format_metrics_table


# ── Config / seeding ──────────────────────────────────────────────────────────

def load_config(config_path: str) -> dict:
    """Load YAML config with (recursive) `_base_` inheritance support."""
    with open(config_path) as f:
        cfg = yaml.safe_load(f)
    if "_base_" in cfg:
        base = load_config(os.path.join(os.path.dirname(config_path), cfg["_base_"]))
        for k, v in cfg.items():
            if k == "_base_":
                continue
            if isinstance(v, dict) and isinstance(base.get(k), dict):
                base[k].update(v)
            else:
                base[k] = v
        cfg = base
    return cfg


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    tf.random.set_seed(seed)


def setup_device(device: str) -> bool:
    """Returns True if a GPU is in use."""
    if device in ("cpu",):
        tf.config.set_visible_devices([], "GPU")
        return False
    gpus = tf.config.list_physical_devices("GPU")
    for g in gpus:
        try:
            tf.config.experimental.set_memory_growth(g, True)
        except RuntimeError:
            pass
    return len(gpus) > 0


# ── LR schedule & loss scaling ────────────────────────────────────────────────

class WarmupCosineScheduler:
    """Linear warm-up for `warmup_steps` optimizer steps, then cosine annealing to `eta_min`."""

    def __init__(self, base_lrs: List[float], warmup_steps: int, total_steps: int,
                 eta_min: float = 1e-7) -> None:
        self.base_lrs = list(base_lrs)
        self.warmup_steps = max(1, warmup_steps)
        self.total_steps = max(total_steps, self.warmup_steps + 1)
        self.eta_min = eta_min
        self._step = 0

    def get_lrs(self) -> List[float]:
        s = self._step
        if s < self.warmup_steps:
            f = (s + 1) / self.warmup_steps
            return [b * f for b in self.base_lrs]
        progress = min(1.0, (s - self.warmup_steps) / max(1, self.total_steps - self.warmup_steps))
        cos = 0.5 * (1.0 + math.cos(math.pi * progress))
        return [self.eta_min + (b - self.eta_min) * cos for b in self.base_lrs]

    def step(self) -> None:
        self._step += 1

    def state_dict(self) -> dict:
        return {"step": self._step}

    def load_state_dict(self, state: dict) -> None:
        self._step = int(state["step"])


class LossScaler:
    """
    Minimal dynamic loss scaling for float16 training (not needed for float32 — scale stays 1).
    Overflowed micro-batches are skipped and the scale is halved; it doubles after `growth_interval`
    good steps.
    """

    def __init__(self, enabled: bool, init_scale: float = 2.0 ** 15, growth_interval: int = 2000) -> None:
        self.enabled = enabled
        self.scale = init_scale if enabled else 1.0
        self.growth_interval = growth_interval
        self._good = 0

    def on_overflow(self) -> None:
        if self.enabled:
            self.scale = max(1.0, self.scale / 2.0)
        self._good = 0

    def on_good_step(self) -> None:
        if not self.enabled:
            return
        self._good += 1
        if self._good >= self.growth_interval:
            self.scale *= 2.0
            self._good = 0


# ── Checkpoints (a checkpoint is a DIRECTORY) ─────────────────────────────────
#   <dir>/model.weights.h5   model weights
#   <dir>/optimizers.npz     state of the two optimizers
#   <dir>/meta.json          epoch, best_ap, histories, scheduler step, config

def save_checkpoint(path: str, model, optimizers: Dict[str, keras.optimizers.Optimizer], meta: dict) -> None:
    os.makedirs(path, exist_ok=True)
    model.save_weights(os.path.join(path, "model.weights.h5"))
    arrays = {}
    for name, opt in optimizers.items():
        for i, v in enumerate(opt.variables):
            arrays[f"{name}__{i}"] = np.asarray(v.numpy())
    np.savez(os.path.join(path, "optimizers.npz"), **arrays)
    with open(os.path.join(path, "meta.json"), "w") as f:
        json.dump(meta, f, indent=2, default=str)


def save_all_checkpoints(checkpoint_dir: str, model, optimizers, meta: dict,
                         epoch: int, is_best: bool, save_every: int) -> None:
    save_checkpoint(os.path.join(checkpoint_dir, "checkpoint_latest"), model, optimizers, meta)
    if save_every and epoch % save_every == 0:
        save_checkpoint(os.path.join(checkpoint_dir, f"checkpoint_epoch_{epoch:04d}"), model, optimizers, meta)
    if is_best:
        save_checkpoint(os.path.join(checkpoint_dir, "checkpoint_best"), model, optimizers, meta)


def load_meta(path: str) -> dict:
    with open(os.path.join(path, "meta.json")) as f:
        return json.load(f)


def load_model_weights(model, path: str) -> None:
    model.load_weights(os.path.join(path, "model.weights.h5"))


def load_checkpoint(path: str, model, optimizers: Dict[str, keras.optimizers.Optimizer]) -> dict:
    """Restore model + optimizer state from a checkpoint directory; returns its meta dict."""
    load_model_weights(model, path)
    npz_path = os.path.join(path, "optimizers.npz")
    if os.path.exists(npz_path):
        data = np.load(npz_path)
        for name, opt in optimizers.items():
            for i, v in enumerate(opt.variables):
                key = f"{name}__{i}"
                if key in data.files and tuple(data[key].shape) == tuple(v.shape):
                    v.assign(data[key])
    return load_meta(path)


# ── Inference helpers ─────────────────────────────────────────────────────────

def make_infer_fn(model):
    """Compiled inference function: images -> (foreground score (B,N), boxes (B,N,4) cxcywh)."""
    @tf.function(reduce_retracing=True)
    def infer(images):
        out = model(images, training=False)
        scores = tf.nn.softmax(out["pred_logits"], axis=-1)[:, :, 0]
        return scores, out["pred_boxes"]
    return infer


def collect_predictions(model, dataset: tf.data.Dataset, score_threshold: float = 0.01,
                        category_id: int = 0, image_size: int = 320,
                        max_batches: Optional[int] = None, show_progress: bool = True) -> List[Dict]:
    """
    Run inference and return COCO-format predictions in ORIGINAL image coordinates:
        {'image_id', 'bbox': [x, y, w, h] (pixels), 'score', 'category_id'}
    The letterbox padding (top/bottom) is removed again.
    """
    infer = make_infer_fn(model)
    preds: List[Dict] = []
    it = dataset if max_batches is None else dataset.take(max_batches)
    for batch in tqdm(it, desc="Inference", leave=False, disable=not show_progress):
        scores, boxes = infer(batch["images"])
        scores, boxes = scores.numpy(), boxes.numpy()
        image_ids = batch["image_ids"].numpy()
        orig = batch["orig_sizes"].numpy()

        for b in range(scores.shape[0]):
            H0, W0 = float(orig[b, 0]), float(orig[b, 1])
            pad_top = (image_size - H0) // 2
            keep = np.nonzero(scores[b] > score_threshold)[0]
            for q in keep:
                cx, cy, w, h = boxes[b, q]
                x1 = max(0.0, (cx - w / 2) * image_size)
                y1 = max(0.0, (cy - h / 2) * image_size - pad_top)
                bw = min(w * image_size, W0 - x1)
                bh = min(h * image_size, H0 - y1)
                preds.append({
                    "image_id": int(image_ids[b]),
                    "bbox": [round(float(x1), 4), round(float(y1), 4), round(float(bw), 4), round(float(bh), 4)],
                    "score": round(float(scores[b, q]), 6),
                    "category_id": int(category_id),
                })
    return preds


# ── Compiled train / apply steps ──────────────────────────────────────────────

def make_train_fns(model, criterion, opt_bb, opt_main, bb_vars, other_vars, grad_clip: float):
    all_vars = bb_vars + other_vars
    n_bb = len(bb_vars)

    @tf.function(reduce_retracing=True)
    def compute_grads(images, lcnr_maps, gt_boxes, gt_labels, gt_counts, loss_scale):
        targets = {"boxes": gt_boxes, "labels": gt_labels, "counts": gt_counts}
        with tf.GradientTape() as tape:
            out = model(images, lcnr_maps, training=True)
            losses = criterion(out, targets)
            scaled = losses["loss_total"] * loss_scale
        grads = tape.gradient(scaled, all_vars)
        grads = [tf.zeros(v.shape, tf.float32) if g is None else tf.cast(g, tf.float32) / loss_scale
                 for g, v in zip(grads, all_vars)]
        finite = tf.reduce_all([tf.reduce_all(tf.math.is_finite(g)) for g in grads])
        return grads, losses, finite

    @tf.function
    def add_grads(a, b):
        return [x + y for x, y in zip(a, b)]

    @tf.function
    def apply_grads(grads, n_accum):
        grads = [g / n_accum for g in grads]
        if grad_clip and grad_clip > 0:
            grads, gnorm = tf.clip_by_global_norm(grads, grad_clip)
        else:
            gnorm = tf.linalg.global_norm(grads)
        opt_bb.apply_gradients(zip(grads[:n_bb], bb_vars))
        opt_main.apply_gradients(zip(grads[n_bb:], other_vars))
        return gnorm

    return compute_grads, add_grads, apply_grads


# ── Main ──────────────────────────────────────────────────────────────────────

def main() -> None:
    parser = argparse.ArgumentParser(description="Train Hybrid EM-DETR (TensorFlow)")
    parser.add_argument("--config", default="configs/base.yaml")
    parser.add_argument("--resume", default=None, help="Checkpoint directory to resume from.")
    parser.add_argument("--device", default="auto", choices=["auto", "gpu", "cuda", "cpu"])
    parser.add_argument("--experiment_name", default="train")
    parser.add_argument("--epochs", type=int, default=None, help="Override train.epochs.")
    parser.add_argument("--debug_batches", type=int, default=None,
                        help="Use only N batches per epoch (smoke test). Validates every epoch.")
    args = parser.parse_args()

    cfg = load_config(args.config)
    d_cfg, m_cfg, t_cfg, l_cfg = cfg["dataset"], cfg["model"], cfg["train"], cfg["loss"]
    if args.epochs is not None:
        t_cfg["epochs"] = args.epochs

    exp_name = args.experiment_name if args.experiment_name != "train" else Path(args.config).stem
    checkpoint_dir, log_dir = t_cfg["checkpoint_dir"], t_cfg["log_dir"]
    os.makedirs(checkpoint_dir, exist_ok=True)

    set_seed(t_cfg.get("seed", 42))
    has_gpu = setup_device("cpu" if args.device == "cpu" else "auto")
    use_mp = bool(t_cfg.get("mixed_precision", False)) and has_gpu
    if use_mp:
        keras.mixed_precision.set_global_policy("mixed_float16")

    logger = Logger(log_dir, exp_name)
    logger.info(f"Experiment: {exp_name}")
    logger.info(f"Device: {'gpu' if has_gpu else 'cpu'} | mixed_precision={use_mp} | TF {tf.__version__}")
    logger.info(f"Config: {args.config}")

    # ── dataset statistics ───────────────────────────────────────────────
    stats_file = d_cfg.get("stats_file", "data/dataset_stats.json")
    if os.path.exists(stats_file):
        mean, std = load_dataset_stats(stats_file)
        logger.info(f"Loaded dataset stats: mean={mean:.2f}, std={std:.2f}")
    else:
        logger.info("Computing dataset statistics (one-time)...")
        mean, std = compute_dataset_stats(d_cfg["train_ann"], d_cfg["img_root"], 500, stats_file)
        logger.info(f"Dataset stats: mean={mean:.2f}, std={std:.2f}")

    # ── data ─────────────────────────────────────────────────────────────
    ds_kwargs = dict(
        ann_file=d_cfg["train_ann"], img_root=d_cfg["img_root"], lcnr_cache_file=d_cfg["lcnr_cache"],
        mean=mean, std=std, val_split=d_cfg["val_split"], val_seed=d_cfg["val_seed"],
        image_size=d_cfg.get("image_size", 320),
        feature_map_size=m_cfg["feature_map_size"], lcnr_tau=m_cfg["lcnr_tau"],
        lcnr_target_follows_flip=d_cfg.get("lcnr_target_follows_flip", True),
    )
    train_set = IIGDataset(split="train", **ds_kwargs)
    val_set = IIGDataset(split="val", **ds_kwargs)
    logger.info(f"Train: {len(train_set)} images | Val: {len(val_set)} images")

    bs, workers = t_cfg["batch_size"], t_cfg.get("num_workers", 4)
    train_ds = train_set.as_tf_dataset(bs, shuffle=True, num_parallel_calls=workers, seed=t_cfg.get("seed", 42))
    val_ds = val_set.as_tf_dataset(bs, shuffle=False, num_parallel_calls=workers)
    val_gt = val_set.coco_gt_dict()

    # ── model ────────────────────────────────────────────────────────────
    model = build_model(cfg)
    n_total = model.count_params()
    n_train = int(sum(np.prod(v.shape) for v in model.trainable_variables))
    logger.info(f"Model parameters: {n_train:,} trainable / {n_total:,} total")

    bb_vars = model.backbone_variables()
    other_vars = model.other_variables()

    accum = max(1, t_cfg.get("grad_accum_steps", 1))
    steps_per_epoch = math.ceil(len(train_set) / bs)
    if args.debug_batches:
        steps_per_epoch = min(steps_per_epoch, args.debug_batches)
    opt_steps_per_epoch = math.ceil(steps_per_epoch / accum)
    total_steps = t_cfg["epochs"] * opt_steps_per_epoch

    mk_opt = lambda lr: keras.optimizers.AdamW(learning_rate=lr, weight_decay=t_cfg["weight_decay"], epsilon=1e-8)
    opt_bb, opt_main = mk_opt(t_cfg["backbone_lr"]), mk_opt(t_cfg["lr"])
    opt_bb.build(bb_vars)
    opt_main.build(other_vars)
    optimizers = {"backbone": opt_bb, "main": opt_main}

    scheduler = WarmupCosineScheduler([t_cfg["backbone_lr"], t_cfg["lr"]],
                                      t_cfg["warmup_steps"], total_steps, t_cfg.get("eta_min", 1e-7))
    scaler = LossScaler(enabled=use_mp)

    matcher = HungarianMatcher(l_cfg["cost_cls"], l_cfg["cost_bbox"], l_cfg["cost_giou"])
    criterion = HybridEMDETRLoss(
        matcher, num_classes=d_cfg["num_classes"],
        lambda_lcnr=l_cfg["lambda_lcnr"], lambda_cls=l_cfg["lambda_cls"],
        lambda_bbox=l_cfg["lambda_bbox"], lambda_giou=l_cfg["lambda_giou"],
        lambda_preaux=l_cfg["lambda_preaux"] if model.use_preaux_loss else 0.0,
    )
    compute_grads, add_grads, apply_grads = make_train_fns(
        model, criterion, opt_bb, opt_main, bb_vars, other_vars, t_cfg.get("grad_clip", 0.0))

    # ── resume ───────────────────────────────────────────────────────────
    start_epoch, best_ap = 0, -1.0
    train_hist: List[dict] = []
    val_hist: List[dict] = []
    if args.resume:
        meta = load_checkpoint(args.resume, model, optimizers)
        start_epoch = int(meta["epoch"])
        best_ap = float(meta.get("best_ap", -1.0))
        train_hist = meta.get("train_loss_history", [])
        val_hist = meta.get("val_metrics_history", [])
        scheduler.load_state_dict(meta["scheduler_state"])
        logger.info(f"Resumed from {args.resume} (epoch {start_epoch}, best AP {best_ap:.4f})")

    # ── training loop ────────────────────────────────────────────────────
    eval_every = 1 if args.debug_batches else t_cfg.get("eval_every", 5)
    keys = ["loss_total", "loss_cls", "loss_bbox", "loss_giou", "loss_preaux", "loss_lcnr"]

    for epoch in range(start_epoch + 1, t_cfg["epochs"] + 1):
        sums = {k: 0.0 for k in keys}
        n_batches = n_skipped = n_acc = 0
        acc_grads = None
        gnorm = float("nan")

        def do_step(grads, n):
            nonlocal gnorm
            lr_bb, lr_main = scheduler.get_lrs()
            opt_bb.learning_rate.assign(lr_bb)
            opt_main.learning_rate.assign(lr_main)
            gnorm = float(apply_grads(grads, tf.constant(float(n))))
            scheduler.step()

        it = train_ds.take(steps_per_epoch)
        for batch in tqdm(it, total=steps_per_epoch, desc=f"Epoch {epoch}/{t_cfg['epochs']}", leave=False):
            grads, losses, finite = compute_grads(
                batch["images"], batch["lcnr_target_maps"], batch["gt_boxes"], batch["gt_labels"],
                batch["gt_counts"], tf.constant(scaler.scale, tf.float32))
            if not bool(finite):
                scaler.on_overflow()
                n_skipped += 1
                continue
            scaler.on_good_step()

            for k in keys:
                sums[k] += float(losses[k])
            n_batches += 1

            acc_grads = grads if acc_grads is None else add_grads(acc_grads, grads)
            n_acc += 1
            if n_acc == accum:
                do_step(acc_grads, n_acc)
                acc_grads, n_acc = None, 0

        if acc_grads is not None:                 # leftover micro-batches at the end of the epoch
            do_step(acc_grads, n_acc)

        avg = {k: sums[k] / max(n_batches, 1) for k in keys}
        msg = (f"Epoch {epoch}: loss={avg['loss_total']:.4f} | cls={avg['loss_cls']:.4f} | "
               f"bbox={avg['loss_bbox']:.4f} | giou={avg['loss_giou']:.4f} | lcnr={avg['loss_lcnr']:.4f}")
        if model.use_preaux_loss:
            msg += f" | preaux={avg['loss_preaux']:.4f}"
        logger.info(msg)
        if n_skipped:
            logger.warning(f"  skipped {n_skipped} batch(es) with non-finite gradients (loss scale={scaler.scale:g})")

        lr_bb, lr_main = scheduler.get_lrs()
        epoch_metrics = {**{f"train/{k}": v for k, v in avg.items()},
                         "train/grad_norm": gnorm, "lr/main": lr_main, "lr/backbone": lr_bb}
        train_hist.append({"epoch": epoch, **avg})

        # ── validation ───────────────────────────────────────────────────
        is_best = False
        if epoch % eval_every == 0 or epoch == t_cfg["epochs"]:
            preds = collect_predictions(model, val_ds, category_id=val_set.category_id,
                                        image_size=val_set.image_size,
                                        max_batches=args.debug_batches)
            metrics = compute_coco_metrics(preds, val_gt)
            logger.info(f"Val AP={metrics['AP']:.4f} | AP50={metrics['AP50']:.4f} | AP75={metrics['AP75']:.4f}")
            epoch_metrics.update({f"val/{k}": v for k, v in metrics.items()})
            val_hist.append({"epoch": epoch, **metrics})
            if metrics["AP"] > best_ap:
                best_ap, is_best = metrics["AP"], True
                logger.info(f"  * New best AP: {best_ap:.4f}")

        logger.log_epoch_metrics(epoch_metrics, epoch)

        meta = {
            "epoch": epoch, "best_ap": best_ap, "experiment_name": exp_name, "config": cfg,
            "scheduler_state": scheduler.state_dict(), "train_loss_history": train_hist,
            "val_metrics_history": val_hist, "dataset_mean": mean, "dataset_std": std,
        }
        save_all_checkpoints(checkpoint_dir, model, optimizers, meta, epoch, is_best, t_cfg.get("save_every", 10))

    logger.info(f"Training finished. Best val AP = {best_ap:.4f}")
    logger.close()


if __name__ == "__main__":
    main()
