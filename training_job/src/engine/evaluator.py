import logging

import matplotlib
import numpy as np
import tensorflow as tf
import wandb
from sklearn.metrics import confusion_matrix

matplotlib.use("Agg")
import matplotlib.pyplot as plt

logger = logging.getLogger(__name__)


def _plot_confusion_matrix(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    class_names: list[str],
) -> plt.Figure:
    """ヒートマップ形式の混同行列を生成する"""
    cm = confusion_matrix(y_true, y_pred)
    cm_norm = cm.astype(float) / cm.sum(axis=1, keepdims=True)

    n = len(class_names)
    fig, ax = plt.subplots(figsize=(max(6, n * 0.9), max(5, n * 0.8)))
    im = ax.imshow(cm_norm, interpolation="nearest", cmap="Blues", vmin=0, vmax=1)
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    ax.set(
        xticks=range(n),
        yticks=range(n),
        xticklabels=class_names,
        yticklabels=class_names,
        xlabel="Predicted",
        ylabel="Actual",
        title="Confusion Matrix (normalized)",
    )
    plt.setp(ax.get_xticklabels(), rotation=45, ha="right", rotation_mode="anchor")

    thresh = 0.5
    for i in range(n):
        for j in range(n):
            color = "white" if cm_norm[i, j] > thresh else "black"
            ax.text(j, i, f"{cm[i, j]}\n({cm_norm[i, j]:.0%})", ha="center", va="center", color=color, fontsize=8)

    fig.tight_layout()
    return fig


def evaluate_and_report(
    model: tf.keras.Model,
    eval_ds,
    class_names: list[str],
) -> dict:
    """モデルを評価し、メトリクスを WandB にレポートする"""
    results = model.evaluate(eval_ds, verbose=1)
    metrics = dict(zip(model.metrics_names, [float(x) for x in results], strict=False))

    y_true_batches, y_pred_batches = [], []

    for batch_x, batch_y in eval_ds:
        preds = model.predict(batch_x, verbose=0)
        y_true_batches.append(tf.argmax(batch_y, axis=1))
        y_pred_batches.append(tf.argmax(preds, axis=1))

    y_true = tf.concat(y_true_batches, axis=0).numpy()
    y_pred = tf.concat(y_pred_batches, axis=0).numpy()

    if wandb.run:
        try:
            wandb.run.summary.update(metrics)

            fig = _plot_confusion_matrix(y_true, y_pred, class_names)
            wandb.log({"confusion_matrix": wandb.Image(fig)})
            plt.close(fig)
        except Exception:
            logger.warning("Failed to log metrics to WandB", exc_info=True)

    return metrics
