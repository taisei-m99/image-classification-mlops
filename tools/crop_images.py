"""CLI: 画像の center crop 前処理。

Usage:
    uv run python tools/crop_images.py --dataset my-dataset [--size 1800] [--data-root data]
"""

from __future__ import annotations

import argparse
import logging
import sys

from dataprep.config import CropConfig
from dataprep.crop import process_images

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
)
logger = logging.getLogger(__name__)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Center-crop images in data/<dataset>/original/ → preprocessed/"
    )
    parser.add_argument(
        "--dataset", required=True, help="Dataset name (e.g. my-dataset)"
    )
    parser.add_argument(
        "--size", type=int, default=1800, help="Crop size in pixels (default: 1800)"
    )
    parser.add_argument(
        "--data-root", default="data", help="Data root directory (default: data)"
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    config = CropConfig(
        dataset=args.dataset,
        crop_size=args.size,
        data_root=args.data_root,
    )

    logger.info("Input:  %s", config.input_dir)
    logger.info("Output: %s", config.output_dir)
    logger.info("Size:   %d", config.crop_size)

    result = process_images(config.input_dir, config.output_dir, config.crop_size)

    logger.info(
        "Result: %d success, %d skipped, %d errors",
        result.success_count,
        result.skip_count,
        result.error_count,
    )

    if result.errors:
        for err in result.errors:
            logger.warning("  %s", err)

    return 1 if result.error_count > 0 else 0


if __name__ == "__main__":
    sys.exit(main())
