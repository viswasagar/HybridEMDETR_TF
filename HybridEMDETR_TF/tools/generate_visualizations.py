import os, sys, json, cv2
os.environ.setdefault('TF_CPP_MIN_LOG_LEVEL', '2')
import tensorflow as tf
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.cm as cm

# Setup root path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from models import build_model
from train import load_config, load_model_weights
from data.iig_dataset import IIGDataset
from data.preprocess import denormalize

OUTPUT_DIR = os.environ.get("VIS_OUT_DIR", "logs/visualizations")
os.makedirs(OUTPUT_DIR, exist_ok=True)

print("[1/5] Loading configuration and weights...")
def load_model(cfg_path, ckpt_dir):
    cfg = load_config(cfg_path)
    model = build_model(cfg)
    load_model_weights(model, ckpt_dir)      # ckpt_dir = checkpoint DIRECTORY (see train.py)
    return cfg, model

cfg1, model1 = load_model("configs/ablation_1_baseline.yaml", "checkpoints/ablation_1_baseline/checkpoint_best")
cfg3, model3 = load_model("configs/ablation_3_lcnr.yaml", "checkpoints/ablation_3_lcnr/checkpoint_best")

print("[2/5] Loading test dataset...")
ds = IIGDataset(
    ann_file=cfg3["dataset"]["test_ann"],
    img_root=cfg3["dataset"]["img_root"],
    lcnr_cache_file=cfg3["dataset"]["lcnr_cache"],
    split="test",
    stats_file="data/dataset_stats.json"
)

mean, std = 141.6125, 77.6786

# Find images with interesting plumes
print("[3/5] Selecting representative test samples across scenes...")
sample_indices = []
for idx in range(len(ds)):
    item = ds[idx]
    if len(item["boxes"]) > 0:
        sample_indices.append(idx)
    if len(sample_indices) >= 12:
        break

def get_predictions(model, image):
    """image: (320, 320, 3) float32 normalised array."""
    out = model(tf.constant(image[None]), training=False)
    scores = tf.nn.softmax(out["pred_logits"][0], axis=-1)[:, 0].numpy()   # foreground prob (100,)
    boxes = out["pred_boxes"][0].numpy()                                   # (100, 4)
    weak = out.get("weak_score_map")
    weak_map = weak[0, :, :, 0].numpy() if weak is not None else None      # (5, 5)
    return scores, boxes, weak_map

print("[4/5] Generating visual comparison panels...")
for i, idx in enumerate(sample_indices[:6]):
    sample = ds[idx]
    img_tensor = sample["image"]
    gt_boxes = sample["boxes"]
    
    # Denormalize image to original 320x240 view
    img_np = img_tensor[:, :, 0]
    img_uint8_320 = denormalize(img_np, mean, std)
    # Remove letterbox 40px padding for natural display (320x240)
    img_cropped = img_uint8_320[40:280, :]
    
    scores1, boxes1, _ = get_predictions(model1, img_tensor)
    scores3, boxes3, weak_map3 = get_predictions(model3, img_tensor)
    
    # Setup 4-column comparative plot:
    # 1. Raw Infrared Image + Ground Truth (Green)
    # 2. Baseline EM-DETR Prediction (Red)
    # 3. Hybrid LCNR Model Prediction (Cyan)
    # 4. Predicted LCNR Weak-Signal Heatmap Overlay
    fig, axes = plt.subplots(1, 4, figsize=(20, 5), dpi=150)
    
    # --- Column 1: Ground Truth ---
    ax1 = axes[0]
    vis_gt = cv2.cvtColor(img_cropped, cv2.COLOR_GRAY2RGB)
    for gb in gt_boxes:
        # gb is in 320x320 letterbox coordinates
        cx, cy, w, h = gb
        x1 = int((cx - w/2) * 320)
        y1 = int((cy - h/2) * 320 - 40)
        x2 = int((cx + w/2) * 320)
        y2 = int((cy + h/2) * 320 - 40)
        cv2.rectangle(vis_gt, (x1, y1), (x2, y2), (0, 255, 0), 2)
        cv2.putText(vis_gt, "GT Plume", (max(0, x1), max(15, y1 - 4)), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 255, 0), 1)
    ax1.imshow(vis_gt)
    ax1.set_title("1. Ground Truth Annotation", fontsize=12, fontweight="bold", color="darkgreen")
    ax1.axis("off")
    
    # --- Column 2: Baseline EM-DETR ---
    ax2 = axes[1]
    vis_b = cv2.cvtColor(img_cropped, cv2.COLOR_GRAY2RGB)
    top_b_idx = np.argsort(scores1)[::-1][:2] # top 2 predictions
    for q in top_b_idx:
        sc = scores1[q]
        if sc > 0.005:
            cx, cy, w, h = boxes1[q]
            x1 = int((cx - w/2) * 320)
            y1 = int((cy - h/2) * 320 - 40)
            x2 = int((cx + w/2) * 320)
            y2 = int((cy + h/2) * 320 - 40)
            cv2.rectangle(vis_b, (x1, y1), (x2, y2), (255, 50, 50), 2)
            cv2.putText(vis_b, f"Baseline ({sc:.2f})", (max(0, x1), max(15, y1 - 4)), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 50, 50), 1)
    ax2.imshow(vis_b)
    ax2.set_title(f"2. Baseline EM-DETR (Max conf: {scores1.max():.2f})", fontsize=12, fontweight="bold", color="darkred")
    ax2.axis("off")
    
    # --- Column 3: Hybrid LCNR Model ---
    ax3 = axes[2]
    vis_h = cv2.cvtColor(img_cropped, cv2.COLOR_GRAY2RGB)
    top_h_idx = np.argsort(scores3)[::-1][:2]
    for q in top_h_idx:
        sc = scores3[q]
        if sc > 0.005:
            cx, cy, w, h = boxes3[q]
            x1 = int((cx - w/2) * 320)
            y1 = int((cy - h/2) * 320 - 40)
            x2 = int((cx + w/2) * 320)
            y2 = int((cy + h/2) * 320 - 40)
            cv2.rectangle(vis_h, (x1, y1), (x2, y2), (0, 200, 255), 2)
            cv2.putText(vis_h, f"Hybrid LCNR ({sc:.2f})", (max(0, x1), max(15, y1 - 4)), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 200, 255), 1)
    ax3.imshow(vis_h)
    ax3.set_title(f"3. Hybrid LCNR Model (Max conf: {scores3.max():.2f})", fontsize=12, fontweight="bold", color="darkblue")
    ax3.axis("off")
    
    # --- Column 4: LCNR Weak-Signal Heatmap Overlay ---
    ax4 = axes[3]
    if weak_map3 is not None:
        # Resize 5x5 heatmap to 320x240
        heatmap = cv2.resize(weak_map3, (320, 240), interpolation=cv2.INTER_CUBIC)
        norm_map = (heatmap - heatmap.min()) / (heatmap.max() - heatmap.min() + 1e-8)
        color_map = (cm.jet(norm_map)[:, :, :3] * 255).astype(np.uint8)
        blend = cv2.addWeighted(cv2.cvtColor(img_cropped, cv2.COLOR_GRAY2RGB), 0.5, color_map, 0.5, 0)
        ax4.imshow(blend)
        ax4.set_title("4. Predicted LCNR Weak-Signal Heatmap", fontsize=12, fontweight="bold", color="purple")
    else:
        ax4.imshow(img_cropped, cmap="gray")
        ax4.set_title("No Weak Map", fontsize=12)
    ax4.axis("off")
    
    plt.tight_layout()
    save_path = os.path.join(OUTPUT_DIR, f"comparison_sample_{i+1}.png")
    plt.savefig(save_path, bbox_inches="tight")
    plt.close()
    print(f"  -> Saved {save_path}")

# Generate Multi-Sample Grid
print("[5/5] Generating Summary Detection Grid...")
fig, axes = plt.subplots(3, 2, figsize=(14, 12), dpi=150)
axes = axes.flatten()

for i, idx in enumerate(sample_indices[:6]):
    sample = ds[idx]
    img_cropped = denormalize(sample["image"][:, :, 0], mean, std)[40:280, :]
    vis = cv2.cvtColor(img_cropped, cv2.COLOR_GRAY2RGB)
    
    # Draw GT
    for gb in sample["boxes"]:
        cx, cy, w, h = gb
        cv2.rectangle(vis, (int((cx - w/2)*320), int((cy - h/2)*320 - 40)),
                           (int((cx + w/2)*320), int((cy + h/2)*320 - 40)), (0, 255, 0), 2)
    
    # Draw Hybrid Model prediction
    scores, boxes, _ = get_predictions(model3, sample["image"])
    best_q = scores.argmax()
    sc = scores[best_q]
    if sc > 0.005:
        cx, cy, w, h = boxes[best_q]
        cv2.rectangle(vis, (int((cx - w/2)*320), int((cy - h/2)*320 - 40)),
                           (int((cx + w/2)*320), int((cy + h/2)*320 - 40)), (0, 200, 255), 2)
        cv2.putText(vis, f"Plume: {sc:.2f}", (max(0, int((cx - w/2)*320)), max(15, int((cy - h/2)*320 - 44))),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 200, 255), 1)
        
    axes[i].imshow(vis)
    axes[i].set_title(f"Test Image #{idx+1} | Conf: {sc:.2f} (Green=GT, Cyan=Pred)", fontsize=10)
    axes[i].axis("off")

grid_path = os.path.join(OUTPUT_DIR, "summary_detection_grid.png")
plt.tight_layout()
plt.savefig(grid_path, bbox_inches="tight")
plt.close()
print(f"Summary Grid Saved -> {grid_path}")
print("All visualizations generated successfully!")
