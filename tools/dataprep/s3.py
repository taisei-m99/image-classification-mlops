"""S3 アップロードロジック。"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from pathlib import Path

import boto3

from dataprep.image_io import discover_images

logger = logging.getLogger(__name__)

CHANNELS = ("train", "val", "test")


@dataclass(frozen=True)
class UploadResult:
    """S3 アップロード結果。"""

    uploaded_count: int = 0
    skipped_count: int = 0
    total_bytes: int = 0
    s3_uris: list[str] = field(default_factory=list)


def check_s3_prefix_exists(s3_client, bucket: str, prefix: str) -> bool:
    """S3 prefix 配下にオブジェクトが存在するか確認する。

    Args:
        s3_client: boto3 S3 client
        bucket: S3 バケット名
        prefix: S3 prefix

    Returns:
        オブジェクトが存在する場合 True
    """
    resp = s3_client.list_objects_v2(Bucket=bucket, Prefix=prefix, MaxKeys=1)
    return resp.get("KeyCount", 0) > 0


def _upload_category(
    s3_client,
    local_dir: Path,
    bucket: str,
    dataset: str,
    category: str,
    *,
    dry_run: bool = False,
) -> UploadResult:
    """1カテゴリ (original or preprocessed) のアップロード処理。"""
    if not local_dir.is_dir():
        return UploadResult()

    uploaded_count = 0
    skipped_count = 0
    total_bytes = 0
    s3_uris: list[str] = []

    for channel in CHANNELS:
        channel_dir = local_dir / channel
        if not channel_dir.is_dir():
            continue

        s3_prefix = f"{category}/{dataset}/{channel}/"

        if check_s3_prefix_exists(s3_client, bucket, s3_prefix):
            image_count = len(discover_images(channel_dir, recursive=True))
            logger.info(
                "Skipping %s/%s (%d local images): S3 prefix already exists",
                category,
                channel,
                image_count,
            )
            skipped_count += image_count
            continue

        image_files = discover_images(channel_dir, recursive=True)
        if not image_files:
            logger.info("No images in %s/%s", category, channel)
            continue

        for image_file in image_files:
            relative = image_file.relative_to(local_dir)
            s3_key = f"{category}/{dataset}/{relative.as_posix()}"
            s3_uri = f"s3://{bucket}/{s3_key}"

            if dry_run:
                logger.info("[DRY RUN] Would upload: %s → %s", image_file, s3_uri)
            else:
                file_size = image_file.stat().st_size
                s3_client.upload_file(str(image_file), bucket, s3_key)
                total_bytes += file_size
                logger.info("Uploaded: %s → %s", image_file, s3_uri)

            uploaded_count += 1
            s3_uris.append(s3_uri)

    return UploadResult(
        uploaded_count=uploaded_count,
        skipped_count=skipped_count,
        total_bytes=total_bytes,
        s3_uris=s3_uris,
    )


def upload_dataset_to_s3(
    local_dir: Path,
    bucket: str,
    dataset: str,
    *,
    dry_run: bool = False,
) -> UploadResult:
    """original/ と preprocessed/ (存在すれば) を S3 にアップロード。

    ルール:
    - data/{dataset}/original/ → s3://{bucket}/original/{dataset}/{channel}/
    - data/{dataset}/preprocessed/ → s3://{bucket}/preprocessed/{dataset}/{channel}/
    - S3 にすでにデータが存在するチャネルはスキップ (上書きしない)

    Args:
        local_dir: data/{dataset}/ ディレクトリ
        bucket: S3 バケット名
        dataset: データセット名
        dry_run: True の場合、実際のアップロードを行わない

    Returns:
        UploadResult
    """
    s3_client = boto3.client("s3")

    total_uploaded = 0
    total_skipped = 0
    total_bytes = 0
    all_uris: list[str] = []

    for category in ("original", "preprocessed"):
        category_dir = local_dir / category
        result = _upload_category(
            s3_client,
            category_dir,
            bucket,
            dataset,
            category,
            dry_run=dry_run,
        )
        total_uploaded += result.uploaded_count
        total_skipped += result.skipped_count
        total_bytes += result.total_bytes
        all_uris.extend(result.s3_uris)

    logger.info(
        "Upload complete: %d uploaded, %d skipped, %d bytes",
        total_uploaded,
        total_skipped,
        total_bytes,
    )
    return UploadResult(
        uploaded_count=total_uploaded,
        skipped_count=total_skipped,
        total_bytes=total_bytes,
        s3_uris=all_uris,
    )
