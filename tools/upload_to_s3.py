"""CLI: データセットを S3 にアップロード。

Usage:
    uv run python tools/upload_to_s3.py --dataset my-dataset [--dry-run] [--data-root data]
"""

from __future__ import annotations

import argparse
import logging
import sys

from dotenv import find_dotenv, load_dotenv

from dataprep.config import UploadConfig
from dataprep.s3 import upload_dataset_to_s3

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
)
logger = logging.getLogger(__name__)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Upload dataset to S3 (original/ and preprocessed/)"
    )
    parser.add_argument(
        "--dataset", required=True, help="Dataset name (e.g. my-dataset)"
    )
    parser.add_argument(
        "--data-root", default="data", help="Data root directory (default: data)"
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Show what would be uploaded without actually uploading",
    )
    return parser.parse_args(argv)


def _get_bucket() -> str:
    """環境変数から S3 バケット名を取得する。"""
    import os

    bucket = os.environ.get("S3_BUCKET_NAME")
    if not bucket:
        logger.error("S3_BUCKET_NAME environment variable is not set. Check your .env file.")
        sys.exit(1)
    return bucket


def main(argv: list[str] | None = None) -> int:
    load_dotenv(find_dotenv())
    args = parse_args(argv)
    bucket = _get_bucket()

    config = UploadConfig(
        dataset=args.dataset,
        data_root=args.data_root,
        bucket=bucket,
        dry_run=args.dry_run,
    )

    local_dir = config.data_root / config.dataset
    logger.info("Dataset: %s", config.dataset)
    logger.info("Bucket:  %s", config.bucket)
    logger.info("Dry run: %s", config.dry_run)

    result = upload_dataset_to_s3(
        local_dir=local_dir,
        bucket=config.bucket,
        dataset=config.dataset,
        dry_run=config.dry_run,
    )

    logger.info(
        "Result: %d uploaded, %d skipped, %.1f MB",
        result.uploaded_count,
        result.skipped_count,
        result.total_bytes / (1024 * 1024) if result.total_bytes else 0,
    )

    return 0


if __name__ == "__main__":
    sys.exit(main())
