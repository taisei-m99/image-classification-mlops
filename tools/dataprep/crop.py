"""Center crop ロジック。

tmp-scripts/crop_images.py からロジックを吸収し、以下を改善:
- print() → logging
- sys.exit() → ProcessingResult dataclass 返却
- 拡張子マッチを image_io.discover_images() に委譲
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from pathlib import Path

from PIL import Image

from dataprep.image_io import discover_images

logger = logging.getLogger(__name__)

CHANNELS = ("train", "val", "test")


@dataclass(frozen=True)
class ProcessingResult:
    """画像処理の結果を表すデータクラス。"""

    success_count: int = 0
    skip_count: int = 0
    error_count: int = 0
    errors: list[str] = field(default_factory=list)


def crop_center(image: Image.Image, crop_size: int) -> Image.Image:
    """画像の中心から指定サイズで正方形に切り取る。

    Args:
        image: PIL Image オブジェクト
        crop_size: 切り取りサイズ (正方形の一辺のピクセル数)

    Returns:
        切り取り後の PIL Image オブジェクト

    Raises:
        ValueError: 画像サイズが crop_size より小さい場合
    """
    width, height = image.size

    if width < crop_size or height < crop_size:
        raise ValueError(
            f"Image size ({width}x{height}) is smaller than "
            f"crop size ({crop_size}x{crop_size})"
        )

    center_x = width // 2
    center_y = height // 2
    half_size = crop_size // 2

    left = center_x - half_size
    top = center_y - half_size
    right = center_x + half_size
    bottom = center_y + half_size

    return image.crop((left, top, right, bottom))


def process_images(
    input_dir: Path,
    output_dir: Path,
    crop_size: int = 1800,
) -> ProcessingResult:
    """original/ 配下の全チャネル(train/val/test)を再帰処理し、
    preprocessed/ にディレクトリ構造を維持して書き出す。

    Args:
        input_dir: 入力ディレクトリ (data/<dataset>/original/)
        output_dir: 出力ディレクトリ (data/<dataset>/preprocessed/)
        crop_size: 切り取りサイズ

    Returns:
        ProcessingResult
    """
    if not input_dir.is_dir():
        return ProcessingResult(errors=[f"Input directory not found: {input_dir}"])

    success_count = 0
    skip_count = 0
    error_count = 0
    errors: list[str] = []

    for channel in CHANNELS:
        channel_dir = input_dir / channel
        if not channel_dir.is_dir():
            logger.info("Channel '%s' not found, skipping", channel)
            continue

        image_files = discover_images(channel_dir, recursive=True)
        if not image_files:
            logger.info("No images found in '%s'", channel)
            continue

        logger.info(
            "Processing channel '%s': %d images", channel, len(image_files)
        )

        for image_file in image_files:
            relative_path = image_file.relative_to(input_dir)
            output_file = output_dir / relative_path
            output_file.parent.mkdir(parents=True, exist_ok=True)

            try:
                with Image.open(image_file) as img:
                    cropped = crop_center(img, crop_size)
                    cropped.save(output_file, quality=95)
                    success_count += 1
                    logger.debug("Cropped: %s", relative_path)
            except ValueError as e:
                skip_count += 1
                errors.append(f"{relative_path}: {e}")
                logger.warning("Skipped %s: %s", relative_path, e)
            except Exception as e:
                error_count += 1
                errors.append(f"{relative_path}: {type(e).__name__}: {e}")
                logger.error("Error processing %s: %s", relative_path, e)

    logger.info(
        "Done: %d success, %d skipped, %d errors",
        success_count,
        skip_count,
        error_count,
    )
    return ProcessingResult(
        success_count=success_count,
        skip_count=skip_count,
        error_count=error_count,
        errors=errors,
    )
