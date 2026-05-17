"""Tests for the generic Registry class and dataset/model registries."""

import pytest

from src.core.registry import Registry


class TestGenericRegistry:
    """Tests for the generic Registry base class."""

    def test_register_and_get(self):
        reg = Registry("Test")

        @reg.register("item_a")
        def builder_a():
            return "a"

        assert reg.get("item_a") is builder_a

    def test_get_nonexistent_raises(self):
        reg = Registry("Test")

        with pytest.raises(ValueError, match="not found"):
            reg.get("missing")

    def test_duplicate_registration_raises(self):
        reg = Registry("Test")

        @reg.register("dup")
        def builder_a():
            return "a"

        with pytest.raises(ValueError, match="already registered"):
            @reg.register("dup")
            def builder_b():
                return "b"

    def test_list(self):
        reg = Registry("Test")

        @reg.register("x")
        def builder_x():
            pass

        @reg.register("y")
        def builder_y():
            pass

        assert reg.list() == ["x", "y"]

    def test_name_property(self):
        reg = Registry("MyRegistry")
        assert reg.name == "MyRegistry"

    def test_remove(self):
        reg = Registry("Test")

        @reg.register("temp")
        def builder_temp():
            pass

        reg._remove("temp")
        assert "temp" not in reg.list()

    def test_error_message_includes_module_info(self):
        reg = Registry("Widget")

        @reg.register("w")
        def builder_w():
            pass

        with pytest.raises(ValueError, match="Widget 'w' is already registered"):
            @reg.register("w")
            def builder_w2():
                pass

    @pytest.mark.parametrize("key", ["", "   "])
    def test_empty_key_raises(self, key):
        reg = Registry("Test")

        with pytest.raises(ValueError, match="non-empty string"):
            reg.register(key)


class TestDatasetRegistry:
    """Tests for src.data.registry (requires TensorFlow)."""

    def test_register_and_get(self):
        pytest.importorskip("tensorflow", reason="TensorFlow not installed")
        from src.data.registry import _registry, get_dataset_builder, register_dataset

        @register_dataset("_test_dataset")
        def dummy_builder(**kwargs):
            return None, None, [], 0

        builder = get_dataset_builder("_test_dataset")
        assert builder is dummy_builder

        _registry._remove("_test_dataset")

    def test_get_nonexistent_raises(self):
        pytest.importorskip("tensorflow", reason="TensorFlow not installed")
        from src.data.registry import get_dataset_builder

        with pytest.raises(ValueError, match="not found"):
            get_dataset_builder("nonexistent_dataset_xyz")

    def test_duplicate_registration_raises(self):
        pytest.importorskip("tensorflow", reason="TensorFlow not installed")
        from src.data.registry import _registry, register_dataset

        @register_dataset("_test_dup_dataset")
        def builder_a(**kwargs):
            return None, None, [], 0

        with pytest.raises(ValueError, match="already registered"):
            @register_dataset("_test_dup_dataset")
            def builder_b(**kwargs):
                return None, None, [], 0

        _registry._remove("_test_dup_dataset")

    def test_list_datasets(self):
        pytest.importorskip("tensorflow", reason="TensorFlow not installed")
        from src.data.registry import list_datasets

        result = list_datasets()
        assert isinstance(result, list)

    def test_stanfordcars_is_registered(self):
        pytest.importorskip("tensorflow", reason="TensorFlow not installed")
        import src.data  # noqa: F401
        from src.data.registry import get_dataset_builder

        builder = get_dataset_builder("stanfordcars")
        assert callable(builder)


class TestModelRegistry:
    """Tests for src.models.registry (requires TensorFlow)."""

    def test_register_and_get(self):
        pytest.importorskip("tensorflow", reason="TensorFlow not installed")
        from src.models.registry import _registry, get_model_builder, register_model

        @register_model("_test_model")
        def dummy_builder(**kwargs):
            return None, None

        builder = get_model_builder("_test_model")
        assert builder is dummy_builder

        _registry._remove("_test_model")

    def test_get_nonexistent_raises(self):
        pytest.importorskip("tensorflow", reason="TensorFlow not installed")
        from src.models.registry import get_model_builder

        with pytest.raises(ValueError, match="not found"):
            get_model_builder("nonexistent_model_xyz")

    def test_duplicate_registration_raises(self):
        pytest.importorskip("tensorflow", reason="TensorFlow not installed")
        from src.models.registry import _registry, register_model

        @register_model("_test_dup_model")
        def builder_a(**kwargs):
            return None, None

        with pytest.raises(ValueError, match="already registered"):
            @register_model("_test_dup_model")
            def builder_b(**kwargs):
                return None, None

        _registry._remove("_test_dup_model")

    def test_list_models(self):
        pytest.importorskip("tensorflow", reason="TensorFlow not installed")
        from src.models.registry import list_models

        result = list_models()
        assert isinstance(result, list)

    def test_efficientnet_is_registered(self):
        pytest.importorskip("tensorflow", reason="TensorFlow not installed")
        import src.models  # noqa: F401
        from src.models.registry import get_model_builder

        builder = get_model_builder("efficientnetv2_b0")
        assert callable(builder)
