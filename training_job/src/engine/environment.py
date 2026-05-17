import logging
import os

import tensorflow as tf

logger = logging.getLogger(__name__)


def set_global_seed(seed: int) -> None:
    """再現性のためにグローバル乱数シードを設定する"""
    tf.keras.utils.set_random_seed(seed)
    if os.getenv("TF_DETERMINISTIC_OPS", "0") == "1":
        tf.config.experimental.enable_op_determinism()
    logger.info("Global seed set to %d", seed)


def setup_gpus() -> None:
    """GPU メモリの動的確保を設定する。GPU が見つからない場合 RuntimeError を送出"""
    gpus = tf.config.list_physical_devices("GPU")
    if gpus:
        try:
            for gpu in gpus:
                tf.config.experimental.set_memory_growth(gpu, True)
            logger.info("Available GPUs: %d", len(gpus))
        except RuntimeError as e:
            logger.error("GPU configuration failed: %s", e)
            raise
    else:
        raise RuntimeError("No GPU found. Training requires GPU.")
