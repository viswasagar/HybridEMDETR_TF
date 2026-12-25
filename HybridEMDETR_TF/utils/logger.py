"""
Logger — console + file + TensorBoard logging for Hybrid EM-DETR (TensorFlow summaries).
"""
import os
import json
import logging
from datetime import datetime
from typing import Dict, Any

import numpy as np


class ColorFormatter(logging.Formatter):
    COLORS = {
        logging.DEBUG: "\033[37m", logging.INFO: "\033[36m", logging.WARNING: "\033[33m",
        logging.ERROR: "\033[31m", logging.CRITICAL: "\033[1;31m",
    }
    RESET = "\033[0m"

    def format(self, record: logging.LogRecord) -> str:
        color = self.COLORS.get(record.levelno, self.RESET)
        return f"{color}{super().format(record)}{self.RESET}"


class Logger:
    def __init__(self, log_dir: str, experiment_name: str, use_tensorboard: bool = True) -> None:
        self.log_dir = log_dir
        self.experiment_name = experiment_name
        self.use_tensorboard = use_tensorboard
        os.makedirs(log_dir, exist_ok=True)

        self.logger = logging.getLogger(experiment_name)
        self.logger.setLevel(logging.DEBUG)
        self.logger.handlers.clear()

        ch = logging.StreamHandler()
        ch.setLevel(logging.INFO)
        ch.setFormatter(ColorFormatter("[%(asctime)s %(levelname)s] %(message)s", "%H:%M:%S"))
        self.logger.addHandler(ch)

        log_file = os.path.join(log_dir, f"{experiment_name}.log")
        fh = logging.FileHandler(log_file, encoding="utf-8")
        fh.setLevel(logging.DEBUG)
        fh.setFormatter(logging.Formatter("[%(asctime)s %(levelname)s] %(message)s"))
        self.logger.addHandler(fh)

        self.writer = None
        if use_tensorboard:
            try:
                import tensorboard  # noqa: F401  (tf.summary needs it at write time)
                import tensorflow as tf
                tb_dir = os.path.join(log_dir, "tensorboard", experiment_name)
                self.writer = tf.summary.create_file_writer(tb_dir)
                self.logger.info(f"TensorBoard logging -> {tb_dir}")
            except Exception as e:                      # pragma: no cover
                self.logger.warning(f"TensorBoard unavailable ({e}) — skipping.")

        self.logger.info(f"Logger initialised. Logs -> {log_file}")

    def info(self, msg: str) -> None: self.logger.info(msg)
    def debug(self, msg: str) -> None: self.logger.debug(msg)
    def warning(self, msg: str) -> None: self.logger.warning(msg)
    def error(self, msg: str) -> None: self.logger.error(msg)

    def log_scalar(self, tag: str, value: float, step: int) -> None:
        if self.writer is not None:
            import tensorflow as tf
            with self.writer.as_default():
                tf.summary.scalar(tag, float(value), step=step)

    def log_scalars(self, tag_dict: Dict[str, float], step: int) -> None:
        for tag, value in tag_dict.items():
            self.log_scalar(tag, value, step)

    def log_image(self, tag: str, image, step: int) -> None:
        """image: (H, W, C) uint8, or (H, W, C) float in [0, 1]."""
        if self.writer is None:
            return
        import tensorflow as tf
        arr = np.asarray(image)
        if arr.dtype == np.uint8:
            arr = arr.astype(np.float32) / 255.0
        with self.writer.as_default():
            tf.summary.image(tag, arr[None], step=step)

    def save_metrics(self, metrics_dict: Dict[str, Any], filepath: str) -> None:
        os.makedirs(os.path.dirname(filepath), exist_ok=True)
        with open(filepath, "w") as f:
            json.dump(metrics_dict, f, indent=2, default=str)
        self.logger.debug(f"Metrics saved -> {filepath}")

    def log_epoch_metrics(self, metrics: Dict[str, Any], epoch: int) -> None:
        metrics["epoch"] = epoch
        metrics["timestamp"] = datetime.now().isoformat()
        self.save_metrics(metrics, os.path.join(self.log_dir, "metrics", f"epoch_{epoch:04d}.json"))
        for k, v in metrics.items():
            if isinstance(v, (int, float)):
                self.log_scalar(k, v, epoch)

    def close(self) -> None:
        if self.writer is not None:
            self.writer.flush()
            self.writer.close()
