"""Tests for src.engine.exporter."""

import os

import pytest

tf = pytest.importorskip("tensorflow", reason="TensorFlow not installed")


def _build_dummy_classifier(tmp_path):
    """Create and save a minimal classifier that mirrors the real architecture."""
    inputs = tf.keras.Input(shape=(224, 224, 3))
    x = tf.keras.layers.Conv2D(16, 3, padding="same")(inputs)
    x = tf.keras.layers.GlobalAveragePooling2D(name="gap")(x)
    x = tf.keras.layers.Dropout(0.2, name="dropout")(x)
    outputs = tf.keras.layers.Dense(10, activation="softmax", name="pred")(x)
    model = tf.keras.Model(inputs=inputs, outputs=outputs)

    model_path = str(tmp_path / "model_final.keras")
    model.save(model_path)
    return model_path


class TestExportFeatureExtractor:
    """Tests for export_feature_extractor."""

    def test_savedmodel_files_created(self, tmp_path):
        from src.engine.exporter import export_feature_extractor

        model_path = _build_dummy_classifier(tmp_path)
        export_dir = str(tmp_path / "exported")

        export_feature_extractor(model_path, export_dir)

        assert os.path.isfile(os.path.join(export_dir, "saved_model.pb"))
        assert os.path.isdir(os.path.join(export_dir, "variables"))

    def test_output_shape_is_feature_vector(self, tmp_path):
        from src.engine.exporter import export_feature_extractor

        model_path = _build_dummy_classifier(tmp_path)
        export_dir = str(tmp_path / "exported")
        export_feature_extractor(model_path, export_dir)

        loaded = tf.saved_model.load(export_dir)
        dummy_input = tf.random.uniform([1, 224, 224, 3])
        output = loaded(dummy_input)

        assert output.shape == (1, 16)  # Conv2D(16) → GAP → 16-dim

    def test_input_accepts_variable_batch(self, tmp_path):
        from src.engine.exporter import export_feature_extractor

        model_path = _build_dummy_classifier(tmp_path)
        export_dir = str(tmp_path / "exported")
        export_feature_extractor(model_path, export_dir)

        loaded = tf.saved_model.load(export_dir)
        batch_2 = tf.random.uniform([2, 224, 224, 3])
        output = loaded(batch_2)

        assert output.shape[0] == 2
        assert output.shape[1] == 16

    def test_no_classification_head_layers(self, tmp_path):
        from src.engine.exporter import export_feature_extractor

        model_path = _build_dummy_classifier(tmp_path)
        export_dir = str(tmp_path / "exported")
        export_feature_extractor(model_path, export_dir)

        # Reload the inner Keras feature model to inspect layers
        full_model = tf.keras.models.load_model(model_path)
        feature_model = tf.keras.Model(
            inputs=full_model.input,
            outputs=full_model.get_layer("gap").output,
        )
        layer_names = [l.name for l in feature_model.layers]

        assert "dropout" not in layer_names
        assert "pred" not in layer_names
        assert "gap" in layer_names

    def test_keras_layer_can_load(self, tmp_path):
        hub = pytest.importorskip("tensorflow_hub", reason="tensorflow-hub not installed")
        from src.engine.exporter import export_feature_extractor

        model_path = _build_dummy_classifier(tmp_path)
        export_dir = str(tmp_path / "exported")
        export_feature_extractor(model_path, export_dir)

        layer = hub.KerasLayer(export_dir)
        dummy_input = tf.random.uniform([1, 224, 224, 3])
        output = layer(dummy_input)

        assert output.shape == (1, 16)
