import tensorflow as tf
from tensorflow.keras import layers, models
from tensorflow.keras.applications import efficientnet_v2

from src.models.registry import register_model


@register_model("efficientnetv2_b0")
def build_model(
    input_shape: tuple[int, int, int],
    num_classes: int,
    dropout_rate: float = 0.2,
) -> tuple[tf.keras.Model, tf.keras.Model]:
    base = efficientnet_v2.EfficientNetV2B0(
        include_top=False,
        include_preprocessing=False,
        weights="imagenet",
        input_shape=input_shape,
    )
    inputs = base.input
    x = base.output
    x = layers.GlobalAveragePooling2D(name="gap")(x)
    if dropout_rate and dropout_rate > 0:
        x = layers.Dropout(dropout_rate, name="dropout")(x)
    outputs = layers.Dense(num_classes, activation="softmax", name="pred")(x)

    model = models.Model(inputs=inputs, outputs=outputs, name="efficientnetv2_b0_finetune")
    return model, base
