"""呼び出し可能なビルダー（データセット、モデル等）の汎用 Registry"""

import logging
from collections.abc import Callable

logger = logging.getLogger(__name__)


class Registry:
    """文字列キーから呼び出し可能なビルダーへのマッピングを管理する名前付き Registry

    Usage:
        registry = Registry("Dataset")

        @registry.register("mnist")
        def build_mnist(**kwargs): ...

        builder = registry.get("mnist")
    """

    def __init__(self, name: str):
        self._name = name
        self._items: dict[str, Callable] = {}

    @property
    def name(self) -> str:
        return self._name

    def register(self, key: str):
        """指定キーでビルダー関数を登録するデコレータ"""
        if not key or not key.strip():
            raise ValueError(f"{self._name} key must be a non-empty string")

        def decorator(fn: Callable) -> Callable:
            if key in self._items:
                existing = self._items[key]
                raise ValueError(
                    f"{self._name} '{key}' is already registered. "
                    f"Existing: {existing.__module__}.{existing.__name__}, "
                    f"Duplicate: {fn.__module__}.{fn.__name__}"
                )
            self._items[key] = fn
            logger.debug("Registered %s: %s", self._name.lower(), key)
            return fn

        return decorator

    def get(self, key: str) -> Callable:
        """キーで登録済みビルダーを取得する"""
        if key not in self._items:
            raise ValueError(f"{self._name} '{key}' not found. Available: {list(self._items.keys())}")
        return self._items[key]

    def list(self) -> list[str]:
        """登録済み全ビルダーの名前一覧を返す"""
        return list(self._items.keys())

    def _remove(self, key: str) -> None:
        """登録済みビルダーを削除する（テスト専用）"""
        self._items.pop(key, None)
