import os
import sys
from pathlib import Path

import pytest

# Ensure training_job/ subdirectory is on the path for imports
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "training_job"))

# Minimal JPEG bytes for dummy image files
_DUMMY_JPEG = b"\xff\xd8\xff\xe0" + b"\x00" * 32


@pytest.fixture()
def make_channel_dir(tmp_path):
    """Factory fixture that creates channel directories with dummy image files.

    Usage:
        channel_path = make_channel_dir("train", {"cat": 5, "dog": 3})
    """

    def _factory(channel: str, class_spec: dict[str, int]) -> Path:
        channel_dir = tmp_path / channel
        channel_dir.mkdir(parents=True, exist_ok=True)
        for class_name, count in class_spec.items():
            class_dir = channel_dir / class_name
            class_dir.mkdir(parents=True, exist_ok=True)
            for i in range(count):
                (class_dir / f"img_{i:04d}.jpg").write_bytes(_DUMMY_JPEG)
        return channel_dir

    return _factory


@pytest.fixture()
def make_pillow_channel_dir(tmp_path):
    """Pillow で読み取り可能な画像ファイルを生成するフィクスチャ。

    Usage:
        channel_path = make_pillow_channel_dir("train", {"cat": 3, "dog": 2}, size=(200, 200))
    """
    from PIL import Image

    def _factory(
        channel: str,
        class_spec: dict[str, int],
        size: tuple[int, int] = (100, 100),
    ) -> Path:
        channel_dir = tmp_path / channel
        channel_dir.mkdir(parents=True, exist_ok=True)
        for class_name, count in class_spec.items():
            class_dir = channel_dir / class_name
            class_dir.mkdir(parents=True, exist_ok=True)
            for i in range(count):
                img = Image.new("RGB", size, color=(i * 30 % 256, 100, 150))
                img.save(class_dir / f"img_{i:04d}.jpg", format="JPEG")
        return channel_dir

    return _factory
