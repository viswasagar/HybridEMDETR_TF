# Hybrid EM-DETR — TensorFlow / Keras port

Full TensorFlow 2 (Keras 3) version of the PyTorch project: model, losses, Hungarian matcher,
tf.data pipeline, training, evaluation, tools and tests.

## Setup
    pip install -r requirements.txt
**GPU note:** TensorFlow >= 2.11 has no native-Windows GPU support. For GPU training use WSL2/Linux
(`pip install "tensorflow[and-cuda]"`, dataset paths become `/mnt/d/...`), or Colab. On native Windows it runs on CPU only.

Edit the dataset paths in `configs/base.yaml` (they still point to `D:/PRO_DATASETS/...`).
Outputs now go to `D:/HybridEMDETR_TF/{checkpoints,logs}` so they don't mix with the PyTorch runs.

## Run
    python data/compute_lcnr.py --config configs/base.yaml     # unchanged, only needed if you want to recompute the cache
    python train.py    --config configs/ablation_6_full.yaml
    python train.py    --config configs/base.yaml --resume checkpoints/ablation_6_full/checkpoint_latest
    python evaluate.py --config configs/base.yaml --checkpoint checkpoints/ablation_6_full/checkpoint_best --visualize
    python train.py --config configs/base.yaml --epochs 2 --debug_batches 5   # smoke test

A checkpoint is a **directory** (`model.weights.h5`, `optimizers.npz`, `meta.json`).
PyTorch `.pth` files cannot be loaded; models must be retrained.

## Tests (no dataset needed except the last two)
    python tests/test_shapes.py          # shapes + gradient reaches every variable, all 6 ablations
    python tests/test_equivalence.py     # hex-shift, pooling, SCASM, seeding, PE, matcher, losses vs NumPy reference
    python tests/make_synthetic_dataset.py --out /tmp/iig_synth   # fake data for smoke tests
    python tests/test_postprocess.py --config <cfg>               # box round-trip -> AP must be 1.0
    python tests/test_overfit.py --config <cfg>                   # overfit one batch

## What changed vs. PyTorch
* Channels-last tensors (B,H,W,C). Padded GT boxes (`gt_boxes`, `gt_labels`, `gt_counts`) instead of lists of dicts.
* Hungarian matching: costs in TF, `scipy.linear_sum_assignment` via `tf.numpy_function`; losses and SCASM are vectorised (no Python batch loops).
* Torch-compatible details kept: BN momentum/eps, exact GELU, AvgPool with `count_include_pad=True`, bilinear `align_corners=False`.
* Backbone: `keras.applications.ResNet50` (ImageNet weights downloaded on first run). Input is rescaled by `backbone_input_scale` because Keras weights expect 0..255-range input. Keras convs carry a bias before BN (+25k params).
* Two LR groups = two AdamW optimizers; global grad-norm clipping; gradient accumulation; warm-up + cosine; float16 + dynamic loss scaling on GPU.
* `train.py` was reconstructed: the zip only had `train.cpython-312.pyc`. LR schedule floor (`eta_min`), exact logging and the default 0.01 score threshold are my best reconstruction.
* **Bug fixed:** the original built the LCNR target map from un-flipped boxes while the image was flipped. Now it follows the flip (`dataset.lcnr_target_follows_flip: false` restores old behaviour).
* **Bug fixed:** `--split val` evaluation compared val predictions against the *entire* train annotation file; now GT is restricted to the split.
* GFLOPs come from the TF profiler (conv + matmul), not thop.
