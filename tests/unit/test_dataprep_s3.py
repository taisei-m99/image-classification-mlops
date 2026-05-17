"""tests for tools/dataprep/s3.py"""

from pathlib import Path
from unittest.mock import MagicMock, call, patch

import pytest
from PIL import Image

from dataprep.s3 import UploadResult, check_s3_prefix_exists, upload_dataset_to_s3


@pytest.fixture()
def mock_s3_client():
    client = MagicMock()
    client.list_objects_v2.return_value = {"KeyCount": 0}
    return client


@pytest.fixture()
def dataset_dir(tmp_path):
    """Create a dataset directory with original/train/classA images."""
    train_dir = tmp_path / "original" / "train" / "classA"
    train_dir.mkdir(parents=True)
    for i in range(2):
        img = Image.new("RGB", (50, 50), color=(i * 100, 0, 0))
        img.save(train_dir / f"img_{i:04d}.jpg")
    return tmp_path


class TestCheckS3PrefixExists:
    def test_exists(self, mock_s3_client):
        mock_s3_client.list_objects_v2.return_value = {"KeyCount": 1}
        assert check_s3_prefix_exists(mock_s3_client, "bucket", "prefix/") is True
        mock_s3_client.list_objects_v2.assert_called_once_with(
            Bucket="bucket", Prefix="prefix/", MaxKeys=1
        )

    def test_not_exists(self, mock_s3_client):
        assert check_s3_prefix_exists(mock_s3_client, "bucket", "prefix/") is False

    def test_no_key_count(self, mock_s3_client):
        mock_s3_client.list_objects_v2.return_value = {}
        assert check_s3_prefix_exists(mock_s3_client, "bucket", "prefix/") is False


class TestUploadDatasetToS3:
    @patch("dataprep.s3.boto3")
    def test_upload_basic(self, mock_boto3, dataset_dir):
        mock_client = MagicMock()
        mock_client.list_objects_v2.return_value = {"KeyCount": 0}
        mock_boto3.client.return_value = mock_client

        result = upload_dataset_to_s3(
            local_dir=dataset_dir,
            bucket="test-bucket",
            dataset="my_dataset",
        )

        assert result.uploaded_count == 2
        assert result.skipped_count == 0
        assert result.total_bytes > 0
        assert len(result.s3_uris) == 2
        for uri in result.s3_uris:
            assert uri.startswith("s3://test-bucket/original/my_dataset/train/classA/")

        assert mock_client.upload_file.call_count == 2

    @patch("dataprep.s3.boto3")
    def test_upload_dry_run(self, mock_boto3, dataset_dir):
        mock_client = MagicMock()
        mock_client.list_objects_v2.return_value = {"KeyCount": 0}
        mock_boto3.client.return_value = mock_client

        result = upload_dataset_to_s3(
            local_dir=dataset_dir,
            bucket="test-bucket",
            dataset="my_dataset",
            dry_run=True,
        )

        assert result.uploaded_count == 2
        assert result.total_bytes == 0
        mock_client.upload_file.assert_not_called()

    @patch("dataprep.s3.boto3")
    def test_skip_existing_s3_prefix(self, mock_boto3, dataset_dir):
        mock_client = MagicMock()
        # Simulate S3 prefix already exists for original/my_dataset/train/
        mock_client.list_objects_v2.return_value = {"KeyCount": 1}
        mock_boto3.client.return_value = mock_client

        result = upload_dataset_to_s3(
            local_dir=dataset_dir,
            bucket="test-bucket",
            dataset="my_dataset",
        )

        assert result.uploaded_count == 0
        assert result.skipped_count == 2
        mock_client.upload_file.assert_not_called()

    @patch("dataprep.s3.boto3")
    def test_upload_with_preprocessed(self, mock_boto3, dataset_dir):
        # Add preprocessed dir
        preprocessed_dir = dataset_dir / "preprocessed" / "train" / "classA"
        preprocessed_dir.mkdir(parents=True)
        img = Image.new("RGB", (50, 50))
        img.save(preprocessed_dir / "img.jpg")

        mock_client = MagicMock()
        mock_client.list_objects_v2.return_value = {"KeyCount": 0}
        mock_boto3.client.return_value = mock_client

        result = upload_dataset_to_s3(
            local_dir=dataset_dir,
            bucket="test-bucket",
            dataset="ds",
        )

        # 2 original + 1 preprocessed
        assert result.uploaded_count == 3

    @patch("dataprep.s3.boto3")
    def test_s3_key_uses_posix_path(self, mock_boto3, dataset_dir):
        mock_client = MagicMock()
        mock_client.list_objects_v2.return_value = {"KeyCount": 0}
        mock_boto3.client.return_value = mock_client

        upload_dataset_to_s3(
            local_dir=dataset_dir,
            bucket="b",
            dataset="ds",
        )

        # Check that S3 keys use forward slashes
        for c in mock_client.upload_file.call_args_list:
            s3_key = c[0][2]
            assert "\\" not in s3_key, f"S3 key contains backslash: {s3_key}"

    @patch("dataprep.s3.boto3")
    def test_empty_dataset(self, mock_boto3, tmp_path):
        mock_client = MagicMock()
        mock_boto3.client.return_value = mock_client

        # Empty dir with just original/ but no channels
        (tmp_path / "original").mkdir()
        result = upload_dataset_to_s3(
            local_dir=tmp_path,
            bucket="b",
            dataset="ds",
        )
        assert result == UploadResult()
