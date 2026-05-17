"""学習済み分類モデルを特徴抽出用 SavedModel としてエクスポートする

エクスポートされたモデルは ``tensorflow_hub.KerasLayer(path)`` と互換性があり、
1280 次元の特徴ベクトル（GlobalAveragePooling2D 出力）を出力する
"""

import logging
import os

import tensorflow as tf

logger = logging.getLogger(__name__)

INPUT_SHAPE = (224, 224, 3)


class _FeatureExtractorModule(tf.Module):
    """KerasLayer 互換の SavedModel シグネチャを生成するラッパー

    ``tf.saved_model.save()`` で直接保存した Keras モデルは
    ``__call__`` に追加引数（training, mask 等）が含まれ、
    ``tensorflow_hub.KerasLayer`` と競合する可能性がある
    このラッパーは ``training=False`` を固定したクリーンな
    単一テンソル ``__call__`` を強制する
    """

    def __init__(self, model):
        super().__init__()
        self.model = model

    @tf.function(
        input_signature=[
            tf.TensorSpec([None, *INPUT_SHAPE], tf.float32),
        ]
    )
    def __call__(self, images):
        return self.model(images, training=False)


def export_feature_extractor(
    model_path: str,
    export_dir: str,
    feature_layer_name: str = "gap",
) -> str:
    """学習済み分類モデルから特徴抽出モデルを構築しエクスポートする

    Args:
        model_path: 学習済み ``.keras`` モデルファイルのパス
        export_dir: TF SavedModel の出力先ディレクトリ
        feature_layer_name: 出力が特徴ベクトルとなるレイヤー名
            （デフォルト ``"gap"`` = GlobalAveragePooling2D）

    Returns:
        成功時は *export_dir* のパス
    """
    full_model = tf.keras.models.load_model(model_path)

    feature_model = tf.keras.Model(
        inputs=full_model.input,
        outputs=full_model.get_layer(feature_layer_name).output,
        name="efficientnetv2_feature_extractor",
    )

    module = _FeatureExtractorModule(feature_model)

    os.makedirs(export_dir, exist_ok=True)

    # export_dir 配下に saved_model.pb, valiables/, assets/（任意）を動的に吐き出す
    tf.saved_model.save(module, export_dir)
    logger.info("Feature extractor exported to %s", export_dir)

    return export_dir
