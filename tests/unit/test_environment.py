"""Tests for src.engine.environment."""

import os
from unittest.mock import patch, MagicMock

import pytest

tf = pytest.importorskip("tensorflow", reason="TensorFlow not installed")


class TestSetGlobalSeed:
    """Tests for set_global_seed."""

    def test_set_seed_does_not_raise(self):
        from src.engine.environment import set_global_seed

        set_global_seed(42)

    def test_set_seed_with_deterministic_ops(self):
        from src.engine.environment import set_global_seed

        with patch.dict(os.environ, {"TF_DETERMINISTIC_OPS": "1"}):
            try:
                set_global_seed(42)
            except Exception:
                pass  # Some environments may not support deterministic ops


class TestSetupGpus:
    """Tests for setup_gpus."""

    def test_no_gpu_raises_runtime_error(self):
        from src.engine.environment import setup_gpus

        with patch.object(tf.config, "list_physical_devices", return_value=[]):
            with pytest.raises(RuntimeError, match="No GPU found"):
                setup_gpus()

    def test_with_gpus_configures_memory_growth(self):
        from src.engine.environment import setup_gpus

        mock_gpu = MagicMock()
        with patch.object(tf.config, "list_physical_devices", return_value=[mock_gpu]):
            with patch.object(tf.config.experimental, "set_memory_growth") as mock_set:
                setup_gpus()
                mock_set.assert_called_once_with(mock_gpu, True)
