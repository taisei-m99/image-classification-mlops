"""データ準備ツール用の Pydantic v2 設定スキーマ。"""

from __future__ import annotations

from pathlib import Path

from pydantic import BaseModel, Field, model_validator


class CropConfig(BaseModel):
    """Center crop 設定。"""

    dataset: str
    data_root: Path = Field(default=Path("data"))
    crop_size: int = Field(default=1800, gt=0, le=10000)

    @property
    def input_dir(self) -> Path:
        return self.data_root / self.dataset / "original"

    @property
    def output_dir(self) -> Path:
        return self.data_root / self.dataset / "preprocessed"


class UploadConfig(BaseModel):
    """S3 アップロード設定。"""

    dataset: str
    data_root: Path = Field(default=Path("data"))
    bucket: str
    dry_run: bool = False

    @property
    def original_dir(self) -> Path:
        return self.data_root / self.dataset / "original"

    @property
    def preprocessed_dir(self) -> Path:
        return self.data_root / self.dataset / "preprocessed"

    @model_validator(mode="after")
    def validate_dirs_exist(self) -> UploadConfig:
        """original/ または preprocessed/ の少なくとも一方が存在すること。"""
        if not self.original_dir.is_dir() and not self.preprocessed_dir.is_dir():
            msg = (
                f"Neither original/ nor preprocessed/ exists under "
                f"{self.data_root / self.dataset}. "
                f"At least one must be present."
            )
            raise ValueError(msg)
        return self
