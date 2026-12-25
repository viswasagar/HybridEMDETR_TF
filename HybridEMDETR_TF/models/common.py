"""
Shared helpers for the TensorFlow port.

Data layout: everything is channels-last (NHWC), the TensorFlow convention.
The PyTorch version used (B, C, H, W); here feature maps are (B, H, W, C).
"""
import math

import numpy as np
from tensorflow import keras
from tensorflow.keras import layers

# PyTorch BatchNorm2d(momentum=0.1, eps=1e-5)  ==  Keras momentum=0.9, epsilon=1e-5
BN_MOMENTUM = 0.9
BN_EPS = 1e-5
LN_EPS = 1e-5


def batch_norm() -> layers.BatchNormalization:
    return layers.BatchNormalization(momentum=BN_MOMENTUM, epsilon=BN_EPS)


def layer_norm() -> layers.LayerNormalization:
    return layers.LayerNormalization(epsilon=LN_EPS)


def gelu() -> layers.Activation:
    # "gelu" string == exact (erf) GELU, same as torch.nn.GELU() default
    return layers.Activation("gelu")


def conv1x1_bn_act(channels: int, act: str = "relu", strides: int = 1) -> keras.Sequential:
    """Conv1x1 (no bias) -> BN -> activation."""
    return keras.Sequential([
        layers.Conv2D(channels, 1, strides=strides, use_bias=False),
        batch_norm(),
        gelu() if act == "gelu" else layers.ReLU(),
    ])


def sinusoidal_pe_2d(H: int, W: int, dim: int) -> np.ndarray:
    """
    2D sinusoidal positional encoding, identical to the PyTorch version.

    First half of the channels encodes the row (y), second half the column (x);
    inside each half, even channels are sin and odd channels are cos.

    Returns: float32 array of shape (H*W, dim).
    """
    dim_half = dim // 2
    div_term = np.exp(
        np.arange(0, dim_half, 2, dtype=np.float32) * (-math.log(10000.0) / dim_half)
    ).astype(np.float32)

    y_pos = np.arange(H, dtype=np.float32)[:, None]
    x_pos = np.arange(W, dtype=np.float32)[:, None]

    pe_y = np.zeros((H, dim_half), np.float32)
    pe_y[:, 0::2] = np.sin(y_pos * div_term)
    pe_y[:, 1::2] = np.cos(y_pos * div_term)

    pe_x = np.zeros((W, dim_half), np.float32)
    pe_x[:, 0::2] = np.sin(x_pos * div_term)
    pe_x[:, 1::2] = np.cos(x_pos * div_term)

    pe = np.concatenate(
        [np.broadcast_to(pe_y[:, None, :], (H, W, dim_half)),
         np.broadcast_to(pe_x[None, :, :], (H, W, dim_half))],
        axis=-1,
    )
    return pe.reshape(H * W, dim).astype(np.float32)
