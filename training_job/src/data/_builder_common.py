"""画像分類タスク用の共通データセットビルダー

共有 Augmentation パイプライン（7 変換 + MixUp）と
全データセットモジュールで使用されるデータセット構築ロジックを提供する
"""

import tensorflow as tf
from tensorflow.keras import layers

AUTOTUNE = tf.data.AUTOTUNE

# ランダムクロップ前のプレリサイズ倍率（クロップ領域にマージンを確保）
CROP_MARGIN_SCALE = 1.1


def build_image_classification_datasets(
    train_dir: str,
    val_dir: str,
    img_size: tuple[int, int],
    batch_size: int,
    seed: int,
    mixup_alpha: float = 0.2,
    mixup_prob: float = 0.5,
    test_dir: str | None = None,
):
    """Augmentation と MixUp 付きの画像分類用 tf.data.Dataset を構築する

    Args:
        train_dir: 学習データディレクトリのパス（クラスサブディレクトリ構成）
        val_dir: 検証データディレクトリのパス
        img_size: ターゲット画像サイズ (height, width)
        batch_size: バッチサイズ
        seed: 乱数シード
        mixup_alpha: MixUp の alpha パラメータ。0 で MixUp 無効
        mixup_prob: バッチごとに MixUp を適用する確率
        test_dir: テストデータディレクトリのパス（省略可）。None = test_ds なし

    Returns:
        (train_ds, val_ds, test_ds, class_names, num_classes)
        test_dir 未指定時は test_ds が None
    """
    train_ds = tf.keras.utils.image_dataset_from_directory(
        train_dir,
        image_size=img_size,
        batch_size=batch_size,
        label_mode="categorical",
        shuffle=True,
        seed=seed,
    )
    val_ds = tf.keras.utils.image_dataset_from_directory(
        val_dir,
        image_size=img_size,
        batch_size=batch_size,
        label_mode="categorical",
        shuffle=False,
    )

    class_names = train_ds.class_names
    num_classes = len(class_names)

    # Rescaling: [0, 255] → [0, 1] (モデル側 include_preprocessing=False と対)
    rescale = layers.Rescaling(1.0 / 255)

    # Augmentation 定義
    resize_h = int(img_size[0] * CROP_MARGIN_SCALE)
    resize_w = int(img_size[1] * CROP_MARGIN_SCALE)

    data_augmentation = tf.keras.Sequential(
        [
            layers.Resizing(resize_h, resize_w, interpolation="bilinear"),
            layers.RandomCrop(img_size[0], img_size[1]),
            layers.RandomFlip("horizontal"),
            layers.RandomRotation(0.05),
            layers.RandomZoom(0.1),
            layers.RandomContrast(0.1),
            layers.RandomTranslation(0.05, 0.05),
        ],
        name="data_augmentation",
    )

    # --- MixUp ロジック ---
    def sample_beta(alpha, shape):
        if alpha <= 0:
            return tf.ones(shape, dtype=tf.float32)
        gamma1 = tf.random.gamma(shape, alpha, dtype=tf.float32)
        gamma2 = tf.random.gamma(shape, alpha, dtype=tf.float32)
        return gamma1 / (gamma1 + gamma2)

    def mixup_batch(x, y, alpha):
        bs = tf.shape(x)[0]
        lam = sample_beta(alpha, [bs, 1, 1, 1])
        index = tf.random.shuffle(tf.range(bs))
        x_shuf = tf.gather(x, index)
        y_shuf = tf.gather(y, index)
        x_mix = x * lam + x_shuf * (1.0 - lam)
        lam_label = tf.squeeze(lam, axis=[2, 3])

        y = tf.cast(y, tf.float32)
        y_shuf = tf.cast(y_shuf, tf.float32)
        y_mix = y * lam_label + y_shuf * (1.0 - lam_label)
        return x_mix, y_mix

    def map_train(x, y):
        x = rescale(x)
        x = data_augmentation(x, training=True)
        if mixup_alpha and mixup_alpha > 0.0:
            do = tf.less(tf.random.uniform((), 0, 1), mixup_prob)
            x, y = tf.cond(do, lambda: mixup_batch(x, y, mixup_alpha), lambda: (x, y))
        return x, y

    train_ds = train_ds.map(map_train, num_parallel_calls=AUTOTUNE).shuffle(1000).prefetch(AUTOTUNE)
    val_ds = val_ds.map(lambda x, y: (rescale(x), y), num_parallel_calls=AUTOTUNE).prefetch(AUTOTUNE)

    test_ds = None
    if test_dir is not None:
        test_ds = (
            tf.keras.utils.image_dataset_from_directory(
                test_dir,
                image_size=img_size,
                batch_size=batch_size,
                label_mode="categorical",
                shuffle=False,
            )
            .map(lambda x, y: (rescale(x), y), num_parallel_calls=AUTOTUNE)
            .prefetch(AUTOTUNE)
        )

    return train_ds, val_ds, test_ds, class_names, num_classes
