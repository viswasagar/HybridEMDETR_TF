"""
ResNet-50 backbone with multi-scale feature extraction for Hybrid EM-DETR (Keras).

Outputs (channels-last) after 1x1 projection to hidden_dim=256:
  S1: stride 8  -> (B, 40, 40, 256)
  S2: stride 16 -> (B, 20, 20, 256)
  S3: stride 32 -> (B, 10, 10, 256)
  S3_star: stride 64 -> (B, 5, 5, 256)

Note on pretrained weights: keras.applications.ResNet50 ships the "Caffe-style"
ImageNet weights (inputs in 0..255 range minus channel mean), whereas the PyTorch
version used torchvision weights (inputs ~unit variance).  `input_scale`
multiplies the dataset-normalised input by ~57.6 (= 255 * 0.226, the ImageNet
std in 0..255 units) so the pretrained filters see activations of the same
magnitude as before.  Set model.backbone_input_scale: 1.0 to disable.
"""
from typing import Dict, List

import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers

from .common import conv1x1_bn_act

# Keras ResNet50 layer-name prefixes that correspond to the torchvision stages
#   stem   -> conv1_*, pool1_*      layer1 -> conv2_*
#   layer2 -> conv3_*               layer3 -> conv4_*       layer4 -> conv5_*
_STAGE_PREFIXES = [("conv1_", "pool1_"), ("conv2_",), ("conv3_",), ("conv4_",)]
_OUTPUT_LAYERS = ["conv3_block4_out", "conv4_block6_out", "conv5_block3_out"]


class ResNetBackbone(layers.Layer):
    """
    Args:
        hidden_dim:    output channels for all projected features (default 256).
        pretrained:    load ImageNet weights (default True; needs internet once).
        freeze_layers: number of leading stages to freeze (0=none, 1=stem,
                       2=stem+layer1, 3=+layer2, 4=+layer3).  Default 2.
        image_size:    square input size (default 320).
        input_scale:   see module docstring.
    """

    def __init__(self, hidden_dim: int = 256, pretrained: bool = True,
                 freeze_layers: int = 2, image_size: int = 320,
                 input_scale: float = 57.63, **kwargs) -> None:
        super().__init__(**kwargs)
        self.hidden_dim = hidden_dim
        self.input_scale = float(input_scale)

        base = keras.applications.ResNet50(
            include_top=False,
            weights="imagenet" if pretrained else None,
            input_shape=(image_size, image_size, 3),
        )
        self.resnet = keras.Model(
            base.input, [base.get_layer(n).output for n in _OUTPUT_LAYERS], name="resnet50_features"
        )
        self._freeze(base, freeze_layers)

        # 1x1 projection heads
        self.proj_s1 = conv1x1_bn_act(hidden_dim, "relu")
        self.proj_s2 = conv1x1_bn_act(hidden_dim, "relu")
        self.proj_s3 = conv1x1_bn_act(hidden_dim, "relu")
        # S3* : stride-2 1x1 conv  (10x10 -> 5x5)
        self.s3_star_proj = conv1x1_bn_act(hidden_dim, "relu", strides=2)

    @staticmethod
    def _freeze(base: keras.Model, n_stages: int) -> None:
        prefixes = tuple(p for stage in _STAGE_PREFIXES[:n_stages] for p in stage)
        if not prefixes:
            return
        for layer in base.layers:
            if layer.name.startswith(prefixes):
                layer.trainable = False   # frozen BN layers also run in inference mode

    def backbone_variables(self) -> List:
        """Trainable pretrained-backbone variables (low-LR group)."""
        return list(self.resnet.trainable_variables)

    def call(self, x, training=False) -> Dict[str, tf.Tensor]:
        """x: (B, 320, 320, 3) normalised input."""
        x = x * tf.cast(self.input_scale, x.dtype)
        s1_raw, s2_raw, s3_raw = self.resnet(x, training=training)   # 40x40x512, 20x20x1024, 10x10x2048

        S1 = self.proj_s1(s1_raw, training=training)
        S2 = self.proj_s2(s2_raw, training=training)
        S3 = self.proj_s3(s3_raw, training=training)
        S3star = self.s3_star_proj(S3, training=training)
        return {"S1": S1, "S2": S2, "S3": S3, "S3_star": S3star}
