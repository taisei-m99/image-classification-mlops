"""Pydantic v2 による学習設定スキーマ

全ハイパーパラメータと設定の Single Source of Truth を提供する
YAML 設定読み込み (run_sagemaker_train.py) と
CLI 引数パース (tools/train.py) の両方で使用される
"""

from __future__ import annotations

from pydantic import BaseModel, Field, field_validator, model_validator


class WandbConfig(BaseModel):
    """WandB 実験トラッキング設定"""

    project_task: str = Field(description="WandB project task identifier")
    group: str = Field(description="WandB run group name")


class Hyperparameters(BaseModel):
    """バリデーション付き学習ハイパーパラメータ"""

    img_size: list[int] = Field(default=[224, 224], min_length=2, max_length=2)
    batch_size: int = Field(default=32, gt=0, le=512)
    epochs: int = Field(default=3, gt=0, le=1000)
    warmup_epochs: int = Field(default=1, ge=0, le=1000)
    base_lr: float = Field(default=3e-4, gt=0, le=1.0)
    finetune_lr: float = Field(default=1e-5, gt=0, le=1.0)
    dropout: float = Field(default=0.2, ge=0, le=1.0)
    weight_decay: float = Field(default=1e-4, ge=0, le=1.0)
    mixup_alpha: float = Field(default=0.2, ge=0)
    mixup_prob: float = Field(default=0.5, ge=0, le=1.0)
    seed: int = Field(default=42, ge=0)
    early_stopping_patience: int = Field(default=5, ge=1, le=100)
    reduce_lr_patience: int = Field(default=3, ge=1, le=100)

    @model_validator(mode="after")
    def validate_epoch_consistency(self) -> Hyperparameters:
        if self.warmup_epochs > self.epochs:
            raise ValueError(f"warmup_epochs ({self.warmup_epochs}) must be <= epochs ({self.epochs})")
        return self

    @model_validator(mode="after")
    def validate_lr_ordering(self) -> Hyperparameters:
        if self.finetune_lr >= self.base_lr:
            raise ValueError(
                f"finetune_lr ({self.finetune_lr}) should be < base_lr ({self.base_lr}) for effective fine-tuning"
            )
        return self

    @model_validator(mode="after")
    def validate_patience_ordering(self) -> Hyperparameters:
        if self.reduce_lr_patience >= self.early_stopping_patience:
            raise ValueError(
                f"reduce_lr_patience ({self.reduce_lr_patience}) must be < "
                f"early_stopping_patience ({self.early_stopping_patience}) "
                "so the model has time to benefit from LR reduction before early stopping"
            )
        return self


class TrainingConfig(BaseModel):
    """トップレベルの学習設定"""

    dataset: str = Field(description="Dataset name registered in registry")
    model: str = Field(description="Model name registered in registry")
    data_channels: list[str] = Field(
        default=["train", "test"],
        min_length=1,
        description="S3 input channel names (e.g. ['train', 'test'] or ['train', 'val', 'test'])",
    )
    wandb: WandbConfig
    hyperparameters: Hyperparameters = Field(default_factory=Hyperparameters)

    @field_validator("data_channels")
    @classmethod
    def validate_data_channels(cls, v: list[str]) -> list[str]:
        if "train" not in v:
            raise ValueError("data_channels must include 'train'")
        allowed = {"train", "val", "test"}
        invalid = set(v) - allowed
        if invalid:
            raise ValueError(f"Invalid channel names: {invalid}. Allowed: {allowed}")
        return v

    def to_sagemaker_hyperparameters(self) -> dict[str, str]:
        """SageMaker 互換のハイパーパラメータ dict に変換する

        SageMaker は全ハイパーパラメータを CLI 引数経由で文字列として渡す
        このメソッドはシリアライズを担い、キー命名を統一する
        （すべてアンダースコア区切り）model_dump() で手動フィールド列挙を回避
        """
        hp_dict = self.hyperparameters.model_dump()
        # img_size はリスト → スペース区切り文字列への特殊シリアライズが必要
        hp_dict["img_size"] = " ".join(map(str, hp_dict["img_size"]))
        return {
            "dataset": self.dataset,
            "model": self.model,
            **{k: str(v) for k, v in hp_dict.items()},
        }

    def to_wandb_config(self) -> dict:
        """WandB 用の構造化 config dict を生成する

        2グループ構成:
        - hyperparameters: Pydantic Hyperparameters モデルから生成
        - meta: 実験メタデータ（将来拡張可能）
        """
        return {
            "hyperparameters": self.hyperparameters.model_dump(),
            "meta": {
                "architecture": self.model,
                "dataset": self.dataset,
            },
        }

    @classmethod
    def from_yaml(cls, data: dict) -> TrainingConfig:
        """パース済み YAML dict から TrainingConfig を生成する"""
        return cls.model_validate(data)

    @classmethod
    def from_args(cls, args) -> TrainingConfig:
        """argparse Namespace から TrainingConfig を生成する

        tools/train.py で SageMaker から渡された CLI 引数をバリデーションする際に使用
        WandB 設定は SageMaker コンテナ内で環境変数経由で設定されるため、
        スキーマバリデーションを満たすためにプレースホルダ値を使用する
        """
        return cls(
            dataset=args.dataset,
            model=args.model,
            wandb=WandbConfig(project_task="placeholder", group="placeholder"),
            hyperparameters=Hyperparameters(
                img_size=list(args.img_size),
                batch_size=args.batch_size,
                epochs=args.epochs,
                warmup_epochs=args.warmup_epochs,
                base_lr=args.base_lr,
                finetune_lr=args.finetune_lr,
                dropout=args.dropout,
                weight_decay=args.weight_decay,
                mixup_alpha=args.mixup_alpha,
                mixup_prob=args.mixup_prob,
                seed=args.seed,
                early_stopping_patience=args.early_stopping_patience,
                reduce_lr_patience=args.reduce_lr_patience,
            ),
        )
