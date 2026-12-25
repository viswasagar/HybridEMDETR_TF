"""
IIGDataset — tf.data pipeline for the IIG infrared gas leak detection dataset (TensorFlow).

Same behaviour as the PyTorch Dataset:
  - COCO JSON loading, 'hongwai/' path-prefix resolution
  - scene-stratified train/val split
  - letterbox padding (240 -> 320), grayscale -> 3 channels, dataset mean/std normalisation
  - augmentation (train only), LCNR target-map construction

The per-image work (PIL + NumPy + cv2) is unchanged and runs inside tf.numpy_function, parallelised
by tf.data.  Boxes are returned PADDED to a fixed length G (plus a `gt_counts` vector) because
TensorFlow batches need static shapes.

Batch dict produced by `as_tf_dataset()`:
    images           (B, 320, 320, 3) float32      channels-last
    lcnr_target_maps (B, 5, 5, 1)     float32
    gt_boxes         (B, G, 4)        float32      normalised cxcywh, zero padded
    gt_labels        (B, G)           int32
    gt_counts        (B,)             int32
    image_ids        (B,)             int64
    orig_sizes       (B, 2)           int32        (height, width)
"""
import os
import json
import random
import math
from collections import defaultdict
from typing import Dict, List, Optional

import numpy as np
import tensorflow as tf
from PIL import Image

from .preprocess import (
    letterbox_pad,
    adjust_bbox_for_letterbox,
    to_3channel,
    normalize,
    apply_augmentation,
    xywh_to_cxcywh_norm,
    load_dataset_stats,
)


class IIGDataset:
    """
    Args:
        ann_file / img_root / lcnr_cache_file / split / image_size / mean / std / stats_file /
        val_split / val_seed / feature_map_size / lcnr_tau : as in the PyTorch version.
        lcnr_target_follows_flip: True (default) builds the LCNR target map from the AUGMENTED
            boxes, so it is mirrored together with the image.  The original PyTorch code built it
            from the un-flipped boxes, which mismatched the image on every flipped sample.
            Set False to reproduce that old behaviour exactly.
    """

    def __init__(
        self,
        ann_file: str,
        img_root: str,
        lcnr_cache_file: str,
        split: str = "train",
        image_size: int = 320,
        mean: Optional[float] = None,
        std: Optional[float] = None,
        stats_file: Optional[str] = None,
        val_split: float = 0.1,
        val_seed: int = 42,
        feature_map_size: int = 5,
        lcnr_tau: float = 0.3,
        lcnr_target_follows_flip: bool = True,
    ) -> None:
        assert split in ("train", "val", "test"), f"split must be train/val/test, got {split}"

        self.img_root = img_root
        self.split = split
        self.image_size = image_size
        self.feature_map_size = feature_map_size
        self.lcnr_tau = lcnr_tau
        self.lcnr_target_follows_flip = lcnr_target_follows_flip

        if mean is not None and std is not None:
            self.mean, self.std = float(mean), float(std)
        elif stats_file and os.path.exists(stats_file):
            self.mean, self.std = load_dataset_stats(stats_file)
        else:
            self.mean, self.std = 128.0, 40.0

        with open(ann_file) as f:
            coco = json.load(f)

        all_images = coco["images"]
        all_annotations = coco["annotations"]
        self.categories = coco["categories"]
        self.category_id = self.categories[0]["id"] if self.categories else 0

        self._img_id_to_info: Dict[int, Dict] = {i["id"]: i for i in all_images}
        self._img_id_to_anns: Dict[int, List] = defaultdict(list)
        for ann in all_annotations:
            self._img_id_to_anns[ann["image_id"]].append(ann)

        if split in ("train", "val"):
            self._image_ids = self._stratified_split(all_images, val_split, val_seed, split)
        else:
            self._image_ids = [i["id"] for i in all_images]

        # fixed padding length for GT boxes
        self.max_boxes = max(1, max((len(self._img_id_to_anns[i]) for i in self._image_ids), default=1))

        self._lcnr_cache: Dict[str, Dict[str, float]] = {}
        if os.path.exists(lcnr_cache_file):
            with open(lcnr_cache_file) as f:
                self._lcnr_cache = json.load(f)
        else:
            print(f"[WARNING] LCNR cache not found at {lcnr_cache_file}. "
                  "Run `python data/compute_lcnr.py` first. Using fallback LCNR=0.5.")

        print(f"[IIGDataset] split={split}, n_images={len(self._image_ids)}, "
              f"mean={self.mean:.2f}, std={self.std:.2f}, max_boxes={self.max_boxes}")

    # ── helpers ──────────────────────────────────────────────────────────────
    def _resolve_path(self, file_name: str) -> str:
        return os.path.join(self.img_root, file_name.replace("hongwai/", "", 1))

    @staticmethod
    def _get_scene(file_name: str) -> str:
        parts = file_name.replace("hongwai/", "").split("/")
        return parts[-2] if len(parts) >= 2 else "unknown"

    def _stratified_split(self, all_images, val_fraction, seed, target_split) -> List[int]:
        rng = random.Random(seed)
        scene_to_ids: Dict[str, List[int]] = defaultdict(list)
        for img_info in all_images:
            scene_to_ids[self._get_scene(img_info["file_name"])].append(img_info["id"])

        train_ids, val_ids = [], []
        for scene, ids in scene_to_ids.items():
            ids_shuffled = ids.copy()
            rng.shuffle(ids_shuffled)
            n_val = max(1, math.ceil(len(ids_shuffled) * val_fraction))
            val_ids.extend(ids_shuffled[:n_val])
            train_ids.extend(ids_shuffled[n_val:])
        return train_ids if target_split == "train" else val_ids

    def _build_lcnr_target_map(self, img_id: int, anns: List[Dict], boxes_xywh: List[List[float]]) -> np.ndarray:
        """(feature_map_size, feature_map_size, 1): exp(-LCNR/tau) under GT boxes, 1.0 elsewhere."""
        H = W = self.feature_map_size
        cell_h = self.image_size / H
        cell_w = self.image_size / W
        target = np.ones((H, W, 1), dtype=np.float32)

        ann_lcnr_map = self._lcnr_cache.get(str(img_id), {})
        for ann, (x, y, bw, bh) in zip(anns, boxes_xywh):
            lcnr = ann_lcnr_map.get(str(ann["id"]), 0.5)
            weak_target = math.exp(-lcnr / self.lcnr_tau)

            col_min = int(max(0, x / cell_w))
            col_max = int(min(W - 1, (x + bw) / cell_w))
            row_min = int(max(0, y / cell_h))
            row_max = int(min(H - 1, (y + bh) / cell_h))
            for row in range(row_min, row_max + 1):
                for col in range(col_min, col_max + 1):
                    target[row, col, 0] = min(float(target[row, col, 0]), weak_target)
        return target

    # ── single sample (NumPy) ────────────────────────────────────────────────
    def __len__(self) -> int:
        return len(self._image_ids)

    def get_item(self, idx: int) -> Dict:
        img_id = self._image_ids[idx]
        img_info = self._img_id_to_info[img_id]
        anns = self._img_id_to_anns[img_id]

        pil_img = Image.open(self._resolve_path(img_info["file_name"])).convert("L")
        img_gray = np.array(pil_img, dtype=np.float32)

        img_padded, tf_info = letterbox_pad(img_gray, self.image_size)
        padded_boxes = [adjust_bbox_for_letterbox(a["bbox"], tf_info) for a in anns]

        img_aug, aug_boxes = apply_augmentation(img_padded, padded_boxes, self.split)

        img_norm = normalize(img_aug, self.mean, self.std)
        image = to_3channel(img_norm).astype(np.float32)                 # (H, W, 3)

        norm_boxes = [xywh_to_cxcywh_norm(b, self.image_size) for b in aug_boxes]
        if norm_boxes:
            boxes = np.asarray(norm_boxes, dtype=np.float32)
        else:
            boxes = np.zeros((0, 4), dtype=np.float32)
        labels = np.zeros(len(boxes), dtype=np.int32)                    # single class -> 0

        lcnr_src = aug_boxes if self.lcnr_target_follows_flip else padded_boxes
        lcnr_target = self._build_lcnr_target_map(img_id, anns, lcnr_src)

        return {
            "image": image,
            "boxes": boxes,
            "labels": labels,
            "lcnr_target_map": lcnr_target,
            "image_id": img_id,
            "orig_size": (img_info["height"], img_info["width"]),
        }

    __getitem__ = get_item

    # ── padded sample for tf.data ────────────────────────────────────────────
    def _padded_sample(self, idx):
        s = self.get_item(int(idx))
        G = self.max_boxes
        n = min(len(s["boxes"]), G)
        boxes = np.zeros((G, 4), np.float32)
        labels = np.zeros((G,), np.int32)
        boxes[:n] = s["boxes"][:n]
        labels[:n] = s["labels"][:n]
        return (s["image"], s["lcnr_target_map"], boxes, labels, np.int32(n),
                np.int64(s["image_id"]), np.asarray(s["orig_size"], np.int32))

    def as_tf_dataset(self, batch_size: int, shuffle: bool = False, num_parallel_calls: int = 4,
                      drop_remainder: bool = False, seed: int = 42) -> tf.data.Dataset:
        S, F_, G = self.image_size, self.feature_map_size, self.max_boxes

        def load(i):
            outs = tf.numpy_function(
                self._padded_sample, [i],
                [tf.float32, tf.float32, tf.float32, tf.int32, tf.int32, tf.int64, tf.int32])
            img, lmap, boxes, labels, cnt, iid, osz = outs
            img.set_shape([S, S, 3]);      lmap.set_shape([F_, F_, 1])
            boxes.set_shape([G, 4]);       labels.set_shape([G])
            cnt.set_shape([]);             iid.set_shape([]);   osz.set_shape([2])
            return {"images": img, "lcnr_target_maps": lmap, "gt_boxes": boxes,
                    "gt_labels": labels, "gt_counts": cnt, "image_ids": iid, "orig_sizes": osz}

        ds = tf.data.Dataset.range(len(self))
        if shuffle:
            ds = ds.shuffle(len(self), seed=seed, reshuffle_each_iteration=True)
        ds = ds.map(load, num_parallel_calls=max(1, num_parallel_calls), deterministic=not shuffle)
        ds = ds.batch(batch_size, drop_remainder=drop_remainder)
        return ds.prefetch(tf.data.AUTOTUNE)

    # ── COCO ground truth restricted to this split (for AP evaluation) ───────
    def coco_gt_dict(self) -> Dict:
        ids = set(self._image_ids)
        return {
            "images": [self._img_id_to_info[i] for i in self._image_ids],
            "annotations": [a for i in self._image_ids for a in self._img_id_to_anns[i]],
            "categories": self.categories,
        }
