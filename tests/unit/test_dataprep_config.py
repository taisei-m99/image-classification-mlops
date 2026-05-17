"""tests for tools/dataprep/config.py"""

from pathlib import Path

import pytest
from pydantic import ValidationError

from dataprep.config import CropConfig, UploadConfig


class TestCropConfig:
    def test_defaults(self):
        cfg = CropConfig(dataset="my_dataset")
        assert cfg.dataset == "my_dataset"
        assert cfg.data_root == Path("data")
        assert cfg.crop_size == 1800

    def test_input_output_dirs(self):
        cfg = CropConfig(dataset="sample", data_root=Path("/tmp/data"))
        assert cfg.input_dir == Path("/tmp/data/sample/original")
        assert cfg.output_dir == Path("/tmp/data/sample/preprocessed")

    def test_crop_size_validation(self):
        with pytest.raises(ValidationError):
            CropConfig(dataset="x", crop_size=0)
        with pytest.raises(ValidationError):
            CropConfig(dataset="x", crop_size=-1)
        with pytest.raises(ValidationError):
            CropConfig(dataset="x", crop_size=10001)

    def test_crop_size_boundary(self):
        cfg = CropConfig(dataset="x", crop_size=1)
        assert cfg.crop_size == 1
        cfg = CropConfig(dataset="x", crop_size=10000)
        assert cfg.crop_size == 10000


class TestUploadConfig:
    def test_defaults(self, tmp_path):
        original = tmp_path / "ds" / "original"
        original.mkdir(parents=True)
        cfg = UploadConfig(dataset="ds", data_root=tmp_path, bucket="my-bucket")
        assert cfg.bucket == "my-bucket"
        assert cfg.dry_run is False

    def test_dirs(self, tmp_path):
        original = tmp_path / "ds" / "original"
        original.mkdir(parents=True)
        cfg = UploadConfig(dataset="ds", data_root=tmp_path, bucket="b")
        assert cfg.original_dir == tmp_path / "ds" / "original"
        assert cfg.preprocessed_dir == tmp_path / "ds" / "preprocessed"

    def test_validation_no_dirs(self, tmp_path):
        with pytest.raises(ValidationError, match="Neither original/ nor preprocessed/"):
            UploadConfig(dataset="missing", data_root=tmp_path, bucket="b")

    def test_validation_only_preprocessed(self, tmp_path):
        preprocessed = tmp_path / "ds" / "preprocessed"
        preprocessed.mkdir(parents=True)
        cfg = UploadConfig(dataset="ds", data_root=tmp_path, bucket="b")
        assert cfg.dataset == "ds"
