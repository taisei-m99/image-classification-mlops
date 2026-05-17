"""画像ファイルの発見・定数を提供するモジュール。"""

from __future__ import annotations

from pathlib import Path

IMAGE_EXTENSIONS = frozenset({".jpg", ".jpeg", ".png"})


def discover_images(directory: Path, *, recursive: bool = False) -> list[Path]:
    """画像ファイルを発見する。case-insensitive 拡張子マッチ。ソート済みリスト返却。

    Args:
        directory: 検索対象ディレクトリ
        recursive: サブディレクトリも再帰的に検索するか

    Returns:
        画像ファイルのパスリスト (ソート済み)
    """
    glob_fn = directory.rglob if recursive else directory.glob
    files = [
        f
        for f in glob_fn("*")
        if f.is_file() and f.suffix.lower() in IMAGE_EXTENSIONS
    ]
    return sorted(files)


def count_images_by_class(directory: Path) -> dict[str, int]:
    """クラスサブディレクトリごとの画像数を返す。

    Args:
        directory: チャネルディレクトリ (train/, val/ など)

    Returns:
        クラス名→画像数のマッピング
    """
    counts: dict[str, int] = {}
    if not directory.is_dir():
        return counts
    for sub in sorted(directory.iterdir()):
        if sub.is_dir():
            counts[sub.name] = len(discover_images(sub, recursive=False))
    return counts
