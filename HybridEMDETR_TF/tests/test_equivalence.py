"""
Numerical cross-check of the hand-ported, non-learned logic against straightforward NumPy
re-implementations of the ORIGINAL PyTorch code (explicit Python loops, same formulas).

    python tests/test_equivalence.py
"""
import os, sys, math
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import cv2
import tensorflow as tf
from scipy.optimize import linear_sum_assignment

from models.common import sinusoidal_pe_2d
from models.decoder import HybridDecoder
from models.hex_dwsp import HexDWSP, _zero_pad_avg_pool
from models.scasm_suppression import SCAsmSuppression
from models.query_seeding import ForegroundAwareQuerySeeding
from losses import HungarianMatcher, HybridEMDETRLoss

rng = np.random.default_rng(0)
failures = []


def check(name, ok, detail=""):
    print(f"  [{'PASS' if ok else 'FAIL'}] {name} {detail}")
    if not ok:
        failures.append(name)


# 1. 2D sinusoidal PE ---------------------------------------------------------------------------
H, W, D = 5, 7, 256
pe = sinusoidal_pe_2d(H, W, D).reshape(H, W, D)
div = np.exp(np.arange(0, D // 2, 2) * (-math.log(10000.0) / (D // 2)))
ref = np.zeros((H, W, D))
for r in range(H):
    for c in range(W):
        for j in range(D // 2):
            f = div[j // 2]
            ref[r, c, j] = math.sin(r * f) if j % 2 == 0 else math.cos(r * f)
            ref[r, c, D // 2 + j] = math.sin(c * f) if j % 2 == 0 else math.cos(c * f)
check("2D sinusoidal PE", np.allclose(pe, ref, atol=1e-5), f"max err {np.abs(pe-ref).max():.2e}")

# 2. query positional encoding from reference points ------------------------------------------
pts = rng.uniform(0, 1, (2, 6, 2)).astype(np.float32)
qpos = HybridDecoder.build_query_pos(tf.constant(pts), D).numpy()
ref = np.zeros((2, 6, D))
for b in range(2):
    for n in range(6):
        x, y = pts[b, n]
        for j in range(D // 2):
            f = div[j // 2]
            ref[b, n, j] = math.sin(x * f) if j % 2 == 0 else math.cos(x * f)
            ref[b, n, D // 2 + j] = math.sin(y * f) if j % 2 == 0 else math.cos(y * f)
check("query positional encoding", np.allclose(qpos, ref, atol=1e-5), f"max err {np.abs(qpos-ref).max():.2e}")

# 3. hex shift ----------------------------------------------------------------------------------
x = rng.normal(size=(2, 5, 5, 3)).astype(np.float32)
hs = HexDWSP(channels=3, rank=2)._hex_shift(tf.constant(x)).numpy()
ref_parts = []
for dr, dc in [(0, 1), (-1, 1), (1, 1), (0, -1), (-1, -1), (1, -1)]:
    s = np.zeros_like(x)
    for i in range(5):
        for j in range(5):
            si, sj = i - dr, j - dc            # content moves by (dr, dc)
            if 0 <= si < 5 and 0 <= sj < 5:
                s[:, i, j, :] = x[:, si, sj, :]
    ref_parts.append(s)
check("hex shift (6 directions)", np.allclose(hs, np.concatenate(ref_parts, -1)))

# 4. zero-padded average pool == torch AvgPool2d(count_include_pad=True) -------------------------
ok = True
for k in (3, 5, 7):
    p = _zero_pad_avg_pool(k)(tf.constant(x)).numpy()
    ref = np.zeros_like(x)
    xp = np.pad(x, ((0, 0), (k // 2, k // 2), (k // 2, k // 2), (0, 0)))
    for i in range(5):
        for j in range(5):
            ref[:, i, j, :] = xp[:, i:i + k, j:j + k, :].sum((1, 2)) / (k * k)
    ok &= np.allclose(p, ref, atol=1e-6)
check("AvgPool 3/5/7 (count_include_pad=True)", ok)

# 5. SCASM channel masks ----------------------------------------------------------------------
sc = SCAsmSuppression(0.5, 0.9)
feat = rng.normal(size=(3, 8, 8, 64)).astype(np.float32)
weak = rng.uniform(0, 1, (3, 5, 5, 1)).astype(np.float32)
out = sc({"S1": tf.constant(feat)}, tf.constant(weak))["S1"].numpy()
rho = 0.5 + 0.4 * weak.mean((1, 2, 3))
ref = np.zeros_like(feat)
for b in range(3):
    k = max(1, round(float(rho[b]) * 64))                       # Python round (half-to-even)
    imp = np.abs(feat[b]).mean((0, 1))
    keep = np.argsort(-imp)[:k]
    ref[b][:, :, keep] = feat[b][:, :, keep]
check("SCASM top-k channel suppression", np.allclose(out, ref))

# 6. query seeding ----------------------------------------------------------------------------
qs = ForegroundAwareQuerySeeding(num_queries=10, num_seeded=4, hidden_dim=8, finest_feat_size=40)
wm = rng.uniform(0, 1, (2, 5, 5, 1)).astype(np.float32)
_, ref_pts = qs(tf.constant(wm))
ref_pts = ref_pts.numpy()
ok = True
for b in range(2):
    fine = cv2.resize(wm[b, :, :, 0], (40, 40), interpolation=cv2.INTER_LINEAR)   # half-pixel bilinear
    cols = np.rint(ref_pts[b, :4, 0] * 40 - 0.5).astype(int)
    rows = np.rint(ref_pts[b, :4, 1] * 40 - 0.5).astype(int)
    picked = fine[rows, cols]
    top = np.sort(fine.reshape(-1))[::-1][:4]
    # bilinear upsampling creates exact ties at the border, so compare the selected SCORES
    # (tie order is arbitrary in PyTorch too) and require distinct pixels
    ok &= np.allclose(np.sort(picked)[::-1], top, atol=1e-6) and len(set(zip(rows, cols))) == 4
check("query seeding reference points (top-M of upsampled map)", ok)
check("learned ref points in [0,1]", bool(((ref_pts[:, 4:] >= 0) & (ref_pts[:, 4:] <= 1)).all()))

# 7. matcher + loss vs per-sample NumPy loops -------------------------------------------------
def np_giou(a, b):
    def xyxy(t):
        return np.stack([t[:, 0] - t[:, 2] / 2, t[:, 1] - t[:, 3] / 2, t[:, 0] + t[:, 2] / 2, t[:, 1] + t[:, 3] / 2], -1)
    a, b = xyxy(a), xyxy(b)
    out = np.zeros((len(a), len(b)))
    for i in range(len(a)):
        for j in range(len(b)):
            ar1 = max(a[i, 2] - a[i, 0], 0) * max(a[i, 3] - a[i, 1], 0)
            ar2 = max(b[j, 2] - b[j, 0], 0) * max(b[j, 3] - b[j, 1], 0)
            iw = max(min(a[i, 2], b[j, 2]) - max(a[i, 0], b[j, 0]), 0)
            ih = max(min(a[i, 3], b[j, 3]) - max(a[i, 1], b[j, 1]), 0)
            inter = iw * ih
            union = ar1 + ar2 - inter
            iou = inter / (union + 1e-6)
            ew = max(max(a[i, 2], b[j, 2]) - min(a[i, 0], b[j, 0]), 0)
            eh = max(max(a[i, 3], b[j, 3]) - min(a[i, 1], b[j, 1]), 0)
            enc = ew * eh
            out[i, j] = iou - (enc - union) / (enc + 1e-6)
    return out


B, N, G = 3, 20, 4
logits = rng.normal(size=(B, N, 2)).astype(np.float32)
boxes = rng.uniform(0.1, 0.9, (B, N, 4)).astype(np.float32); boxes[..., 2:] *= 0.4
pre_logits = rng.normal(size=(B, N, 2)).astype(np.float32)
pre_boxes = rng.uniform(0.1, 0.9, (B, N, 4)).astype(np.float32); pre_boxes[..., 2:] *= 0.4
counts = np.array([3, 0, 1], np.int32)
gt = rng.uniform(0.1, 0.9, (B, G, 4)).astype(np.float32); gt[..., 2:] *= 0.4
labels = np.zeros((B, G), np.int32)

cc, cb, cg = 1.0, 5.0, 2.0
ref_idx, ref_cls, ref_l1, ref_gi, ref_pairs = [], 0.0, 0.0, 0.0, 0
tgt_cls = np.full((B, N), 1, np.int64)
for b in range(B):
    n = counts[b]
    if n == 0:
        ref_idx.append((np.array([], int), np.array([], int))); continue
    probs = np.exp(logits[b]) / np.exp(logits[b]).sum(-1, keepdims=True)
    cost = (cc * -probs[:, labels[b, :n]]
            + cb * np.abs(boxes[b][:, None] - gt[b, :n][None]).sum(-1)
            + cg * -np_giou(boxes[b], gt[b, :n]))
    r, c = linear_sum_assignment(cost)
    ref_idx.append((r, c))
    tgt_cls[b, r] = 0
    ref_l1 += np.abs(boxes[b][r] - gt[b][c]).sum()
    ref_gi += (1 - np.diag(np_giou(boxes[b][r], gt[b][c]))).sum()
    ref_pairs += len(r)
lse = np.log(np.exp(logits).sum(-1))
ce = lse - np.take_along_axis(logits, tgt_cls[..., None], -1)[..., 0]
ref_cls = ce.mean()

matcher = HungarianMatcher(cc, cb, cg)
crit = HybridEMDETRLoss(matcher, 1, lambda_lcnr=0.5)
outs = {"pred_logits": tf.constant(logits), "pred_boxes": tf.constant(boxes),
        "preaux_logits": tf.constant(pre_logits), "preaux_boxes": tf.constant(pre_boxes),
        "lcnr_loss": tf.constant(0.2)}
tg = {"boxes": tf.constant(gt), "labels": tf.constant(labels), "counts": tf.constant(counts)}
match = matcher.match(tf.constant(logits), tf.constant(boxes), tg).numpy()
ok = all(set(zip(*np.nonzero(match[b] >= 0), match[b][match[b] >= 0])) == set(zip(*ref_idx[b])) for b in range(B))
check("Hungarian assignment", ok)

L = {k: float(v) for k, v in crit(outs, tg).items()}
check("loss_cls", abs(L["loss_cls"] - ref_cls) < 1e-5, f"{L['loss_cls']:.6f} vs {ref_cls:.6f}")
check("loss_bbox", abs(L["loss_bbox"] - ref_l1 / ref_pairs) < 1e-5, f"{L['loss_bbox']:.6f} vs {ref_l1/ref_pairs:.6f}")
check("loss_giou", abs(L["loss_giou"] - ref_gi / ref_pairs) < 1e-5, f"{L['loss_giou']:.6f} vs {ref_gi/ref_pairs:.6f}")

# all-empty batch must give finite zero box losses
tg0 = {"boxes": tf.constant(gt), "labels": tf.constant(labels), "counts": tf.constant(np.zeros(B, np.int32))}
L0 = {k: float(v) for k, v in crit(outs, tg0).items()}
check("empty-GT batch finite", all(np.isfinite(v) for v in L0.values()) and L0["loss_bbox"] == 0 and L0["loss_giou"] == 0)

print("\nRESULT:", "ALL PASSED" if not failures else f"{len(failures)} FAILED: {failures}")
sys.exit(1 if failures else 0)
