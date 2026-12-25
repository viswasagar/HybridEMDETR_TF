"""
Evaluation metrics for Hybrid EM-DETR:
  - COCO AP / AP50 / AP75
  - Stratified AP by LCNR tertile (weak / moderate / strong)
  - Formatted metric table
"""
import json
import copy
import tempfile
from typing import Dict, List, Optional, Tuple, Any

import numpy as np


# ── COCO evaluation ────────────────────────────────────────────────────────────

def compute_coco_metrics(
    predictions: List[Dict],
    ground_truth_coco: Dict,
    iou_thresholds: Optional[List[float]] = None,
) -> Dict[str, float]:
    """
    Compute COCO-style AP metrics using pycocotools.

    Args:
        predictions: list of dicts:
            {'image_id': int, 'bbox': [x,y,w,h] (abs pixels),
             'score': float, 'category_id': int}
        ground_truth_coco: COCO-format dict with 'images', 'annotations', 'categories'
        iou_thresholds: list of IoU thresholds; None → use COCO default [0.5:0.95]

    Returns:
        dict with keys: AP, AP50, AP75, AP_small, AP_medium, AP_large
    """
    from pycocotools.coco import COCO
    from pycocotools.cocoeval import COCOeval
    import io, sys

    if len(predictions) == 0:
        return {k: 0.0 for k in ["AP", "AP50", "AP75", "AP_small", "AP_medium", "AP_large"]}

    # Build COCO ground truth object
    with tempfile.NamedTemporaryFile(mode="w", suffix=".json", delete=False) as f:
        json.dump(ground_truth_coco, f)
        gt_path = f.name

    coco_gt = COCO(gt_path)

    # Load predictions
    coco_dt = coco_gt.loadRes(predictions)

    # Run evaluation
    coco_eval = COCOeval(coco_gt, coco_dt, iouType="bbox")
    if iou_thresholds is not None:
        coco_eval.params.iouThrs = np.array(iou_thresholds, dtype=np.float64)

    # Suppress pycocotools stdout
    old_stdout = sys.stdout
    sys.stdout = io.StringIO()
    coco_eval.evaluate()
    coco_eval.accumulate()
    coco_eval.summarize()
    sys.stdout = old_stdout

    stats = coco_eval.stats  # array of 12 standard COCO metrics
    return {
        "AP":        float(stats[0]),
        "AP50":      float(stats[1]),
        "AP75":      float(stats[2]),
        "AP_small":  float(stats[3]),
        "AP_medium": float(stats[4]),
        "AP_large":  float(stats[5]),
    }


# ── Stratified LCNR evaluation ─────────────────────────────────────────────────

def stratify_by_lcnr(
    predictions: List[Dict],
    ground_truth_coco: Dict,
    lcnr_cache: Dict,                      # {str(image_id): {str(ann_id): float}}
    tertile_boundaries: Optional[Tuple[float, float]] = None,
) -> Dict[str, Dict[str, float]]:
    """
    Compute per-stratum AP by splitting ground truth annotations into
    weak / moderate / strong based on their LCNR value.

    Args:
        tertile_boundaries: (low, high) LCNR thresholds.
            Default: computed from the cache (33rd and 67th percentile).
            Weak:     LCNR < low
            Moderate: low <= LCNR < high
            Strong:   LCNR >= high

    Returns:
        {'weak': {AP, AP50, ...}, 'moderate': {...}, 'strong': {...}}
    """
    # Gather all LCNR values to find tertile boundaries
    all_lcnr = [
        v
        for img_dict in lcnr_cache.values()
        for v in img_dict.values()
    ]
    if not all_lcnr:
        return {}

    if tertile_boundaries is None:
        low  = float(np.percentile(all_lcnr, 33))
        high = float(np.percentile(all_lcnr, 67))
    else:
        low, high = tertile_boundaries

    strata_results = {}
    for stratum_name, condition in [
        ("weak",     lambda lcnr: lcnr < low),
        ("moderate", lambda lcnr: low <= lcnr < high),
        ("strong",   lambda lcnr: lcnr >= high),
    ]:
        # Build a filtered COCO gt dict containing only annotations for this stratum
        filtered_anns = []
        for ann in ground_truth_coco["annotations"]:
            img_id  = str(ann["image_id"])
            ann_id  = str(ann["id"])
            lcnr_v  = lcnr_cache.get(img_id, {}).get(ann_id, None)
            if lcnr_v is not None and condition(lcnr_v):
                filtered_anns.append(ann)

        if not filtered_anns:
            strata_results[stratum_name] = {k: 0.0 for k in ["AP", "AP50", "AP75"]}
            continue

        filtered_img_ids = {a["image_id"] for a in filtered_anns}
        filtered_gt = {
            "images":      [i for i in ground_truth_coco["images"] if i["id"] in filtered_img_ids],
            "annotations": filtered_anns,
            "categories":  ground_truth_coco["categories"],
        }

        # Only predictions for those images
        filtered_preds = [p for p in predictions if p["image_id"] in filtered_img_ids]

        metrics = compute_coco_metrics(filtered_preds, filtered_gt)
        strata_results[stratum_name] = {
            "AP":   metrics["AP"],
            "AP50": metrics["AP50"],
            "AP75": metrics["AP75"],
            "n_annotations": len(filtered_anns),
            "lcnr_range": (
                round(min(lcnr_cache.get(str(a["image_id"]), {}).get(str(a["id"]), 0.0) for a in filtered_anns), 4),
                round(max(lcnr_cache.get(str(a["image_id"]), {}).get(str(a["id"]), 0.0) for a in filtered_anns), 4),
            ),
        }

    strata_results["tertile_boundaries"] = {"low": round(low, 4), "high": round(high, 4)}
    return strata_results


# ── Formatting ─────────────────────────────────────────────────────────────────

def format_metrics_table(metrics: Dict[str, Any]) -> str:
    """
    Return a formatted ASCII table from a metrics dict.

    Example output:
    ┌─────────────────────┬──────────┐
    │ Metric              │  Value   │
    ├─────────────────────┼──────────┤
    │ AP                  │   0.312  │
    │ AP50                │   0.821  │
    ...
    """
    lines = []
    lines.append("+-------------------------+----------+")
    lines.append("| Metric                  |  Value   |")
    lines.append("+-------------------------+----------+")

    def _fmt(k: str, v: Any) -> str:
        if isinstance(v, float):
            return f"| {k:<23s} |  {v:6.4f}  |"
        return f"| {k:<23s} |  {str(v):<6s}  |"

    for k, v in metrics.items():
        if isinstance(v, dict):
            lines.append(f"| -- {k.upper():<21s} |          |")
            for sk, sv in v.items():
                lines.append(_fmt(f"  {sk}", sv))
        else:
            lines.append(_fmt(k, v))

    lines.append("+-------------------------+----------+")
    return "\n".join(lines)
