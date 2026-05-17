import logging
import os
from typing import ClassVar

import tensorflow as tf
import wandb
from tensorflow.keras import callbacks, layers, optimizers
from wandb.integration.keras import WandbMetricsLogger

logger = logging.getLogger(__name__)


class _MetricRenamer(callbacks.Callback):
    """WandB ログ前に学習メトリクスをリネームし重複を除去する"""

    _TRAIN_RENAME: ClassVar[dict[str, str]] = {"loss": "train_loss", "accuracy": "train_accuracy", "top5": "train_top5"}
    _DROP: ClassVar[set[str]] = {"lr"}

    def on_epoch_end(self, epoch, logs=None):
        if logs is None:
            return
        for old, new in self._TRAIN_RENAME.items():
            if old in logs:
                logs[new] = logs.pop(old)
        for key in self._DROP:
            logs.pop(key, None)


def compile_model(model: tf.keras.Model, learning_rate: float, weight_decay: float) -> None:
    optimizer = optimizers.AdamW(learning_rate=learning_rate, weight_decay=weight_decay)
    model.compile(
        optimizer=optimizer,
        loss="categorical_crossentropy",
        metrics=[
            "accuracy",
            tf.keras.metrics.TopKCategoricalAccuracy(k=5, name="top5"),
        ],
    )


def get_callbacks(
    model_dir: str,
    early_stopping_patience: int = 5,
    reduce_lr_patience: int = 3,
):
    ckpt_path = os.path.join(model_dir, "ckpt_best.keras")

    cbs = [
        callbacks.ModelCheckpoint(
            ckpt_path,
            monitor="val_accuracy",
            save_best_only=True,
            save_weights_only=False,
        ),
        callbacks.EarlyStopping(
            monitor="val_accuracy",
            patience=early_stopping_patience,
            restore_best_weights=True,
        ),
        callbacks.ReduceLROnPlateau(
            monitor="val_loss",
            factor=0.2,
            patience=reduce_lr_patience,
            min_lr=1e-7,
        ),
    ]

    if wandb.run:
        cbs.append(_MetricRenamer())
        cbs.append(WandbMetricsLogger(log_freq="epoch"))

    return cbs


def train_with_finetuning(
    model: tf.keras.Model,
    base: tf.keras.Model,
    train_ds,
    val_ds,
    epochs: int,
    warmup_epochs: int,
    base_lr: float,
    finetune_lr: float,
    model_dir: str,
    freeze_batch_norm: bool = True,
    weight_decay: float = 1e-4,
    early_stopping_patience: int = 5,
    reduce_lr_patience: int = 3,
):
    # ウォームアップフェーズ: ベースモデルを凍結し、ヘッドのみ学習
    base.trainable = False
    compile_model(model, learning_rate=base_lr, weight_decay=weight_decay)
    cb = get_callbacks(model_dir, early_stopping_patience, reduce_lr_patience)

    initial_epoch = 0

    if warmup_epochs > 0:
        logger.info("Phase 1/2: Warmup for %d epochs (base frozen, lr=%s)", warmup_epochs, base_lr)
        model.fit(
            train_ds,
            validation_data=val_ds,
            epochs=warmup_epochs,
            callbacks=cb,
            verbose=1,
        )
        initial_epoch = warmup_epochs

    # ファインチューニングフェーズ: ベースモデルを解凍（要求時は BatchNorm を凍結維持）
    logger.info("Phase 2/2: Fine-tuning (lr=%s, freeze_bn=%s)", finetune_lr, freeze_batch_norm)
    base.trainable = True
    if freeze_batch_norm:
        for layer in base.layers:
            if isinstance(layer, layers.BatchNormalization):
                layer.trainable = False

    compile_model(model, learning_rate=finetune_lr, weight_decay=weight_decay)

    if epochs > initial_epoch:
        model.fit(
            train_ds,
            validation_data=val_ds,
            epochs=epochs,
            initial_epoch=initial_epoch,
            callbacks=cb,
            verbose=1,
        )

    # 最終モデルを保存
    final_model_path = os.path.join(model_dir, "model_final.keras")
    model.save(final_model_path)
    logger.info("Model saved to %s", final_model_path)

    return final_model_path
