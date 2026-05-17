"""Tests for src.config - Pydantic training configuration schema."""

import pytest
from pydantic import ValidationError

from src.config import Hyperparameters, TrainingConfig, WandbConfig


class TestHyperparameters:
    """Tests for Hyperparameters validation."""

    def test_valid_defaults(self):
        hp = Hyperparameters()
        assert hp.batch_size == 32
        assert hp.epochs == 3
        assert hp.warmup_epochs == 1
        assert hp.img_size == [224, 224]

    def test_valid_custom_values(self):
        hp = Hyperparameters(
            img_size=[384, 384],
            batch_size=64,
            epochs=10,
            warmup_epochs=2,
            base_lr=1e-3,
            finetune_lr=1e-5,
        )
        assert hp.img_size == [384, 384]
        assert hp.batch_size == 64

    def test_invalid_batch_size_zero(self):
        with pytest.raises(ValidationError, match="batch_size"):
            Hyperparameters(batch_size=0)

    def test_invalid_batch_size_negative(self):
        with pytest.raises(ValidationError, match="batch_size"):
            Hyperparameters(batch_size=-1)

    def test_invalid_epochs_zero(self):
        with pytest.raises(ValidationError, match="epochs"):
            Hyperparameters(epochs=0)

    def test_invalid_dropout_over_one(self):
        with pytest.raises(ValidationError, match="dropout"):
            Hyperparameters(dropout=1.5)

    def test_invalid_mixup_prob_over_one(self):
        with pytest.raises(ValidationError, match="mixup_prob"):
            Hyperparameters(mixup_prob=2.0)

    def test_warmup_exceeds_epochs(self):
        with pytest.raises(ValidationError, match="warmup_epochs"):
            Hyperparameters(epochs=2, warmup_epochs=5)

    def test_warmup_equals_epochs_is_valid(self):
        hp = Hyperparameters(epochs=5, warmup_epochs=5)
        assert hp.warmup_epochs == hp.epochs

    def test_finetune_lr_must_be_less_than_base_lr(self):
        with pytest.raises(ValidationError, match="finetune_lr"):
            Hyperparameters(base_lr=1e-4, finetune_lr=1e-3)

    def test_finetune_lr_equals_base_lr_rejected(self):
        with pytest.raises(ValidationError, match="finetune_lr"):
            Hyperparameters(base_lr=1e-4, finetune_lr=1e-4)

    def test_img_size_must_have_two_elements(self):
        with pytest.raises(ValidationError, match="img_size"):
            Hyperparameters(img_size=[224])

    def test_img_size_three_elements_rejected(self):
        with pytest.raises(ValidationError, match="img_size"):
            Hyperparameters(img_size=[224, 224, 3])


class TestWandbConfig:
    """Tests for WandbConfig validation."""

    def test_valid_config(self):
        wc = WandbConfig(project_task="image_classification", group="exp-group")
        assert wc.project_task == "image_classification"
        assert wc.group == "exp-group"

    def test_missing_project_task(self):
        with pytest.raises(ValidationError, match="project_task"):
            WandbConfig(group="exp-group")

    def test_missing_group(self):
        with pytest.raises(ValidationError, match="group"):
            WandbConfig(project_task="image_classification")


class TestTrainingConfig:
    """Tests for TrainingConfig validation and serialization."""

    def _make_config(self, **overrides):
        base = {
            "dataset": "stanfordcars",
            "model": "efficientnetv2_b0",
            "wandb": {"project_task": "image_classification", "group": "sample-group"},
            "hyperparameters": {
                "img_size": [224, 224],
                "batch_size": 32,
                "epochs": 3,
                "warmup_epochs": 1,
                "base_lr": 3e-4,
                "finetune_lr": 1e-5,
                "dropout": 0.2,
                "weight_decay": 1e-4,
                "mixup_alpha": 0.2,
                "mixup_prob": 0.5,
                "seed": 42,
            },
        }
        return {**base, **overrides}

    def test_from_yaml_valid(self):
        data = self._make_config()
        config = TrainingConfig.from_yaml(data)
        assert config.dataset == "stanfordcars"
        assert config.model == "efficientnetv2_b0"
        assert config.hyperparameters.batch_size == 32

    def test_from_yaml_missing_dataset(self):
        data = self._make_config()
        del data["dataset"]
        with pytest.raises(ValidationError, match="dataset"):
            TrainingConfig.from_yaml(data)

    def test_from_yaml_missing_model(self):
        data = self._make_config()
        del data["model"]
        with pytest.raises(ValidationError, match="model"):
            TrainingConfig.from_yaml(data)

    def test_from_yaml_invalid_hyperparameters(self):
        data = self._make_config()
        data["hyperparameters"]["batch_size"] = -1
        with pytest.raises(ValidationError):
            TrainingConfig.from_yaml(data)

    def test_to_sagemaker_hyperparameters(self):
        data = self._make_config()
        config = TrainingConfig.from_yaml(data)
        sm_hp = config.to_sagemaker_hyperparameters()

        assert sm_hp["dataset"] == "stanfordcars"
        assert sm_hp["model"] == "efficientnetv2_b0"
        assert sm_hp["img_size"] == "224 224"
        assert sm_hp["batch_size"] == "32"
        assert sm_hp["epochs"] == "3"
        assert sm_hp["warmup_epochs"] == "1"
        assert sm_hp["seed"] == "42"

    def test_sagemaker_hp_keys_all_underscore(self):
        """All SageMaker HP keys should use underscores (unified naming)."""
        data = self._make_config()
        config = TrainingConfig.from_yaml(data)
        sm_hp = config.to_sagemaker_hyperparameters()

        for key in sm_hp:
            assert "-" not in key, f"Key '{key}' contains hyphen. Use underscores."

    def test_default_hyperparameters_used_when_omitted(self):
        data = {
            "dataset": "stanfordcars",
            "model": "efficientnetv2_b0",
            "wandb": {"project_task": "task", "group": "grp"},
        }
        config = TrainingConfig.from_yaml(data)
        assert config.hyperparameters.batch_size == 32
        assert config.hyperparameters.epochs == 3

    def test_data_channels_default(self):
        data = self._make_config()
        config = TrainingConfig.from_yaml(data)
        assert config.data_channels == ["train", "test"]

    def test_data_channels_three_splits(self):
        data = self._make_config(data_channels=["train", "val", "test"])
        config = TrainingConfig.from_yaml(data)
        assert config.data_channels == ["train", "val", "test"]

    def test_data_channels_not_in_sagemaker_hp(self):
        data = self._make_config(data_channels=["train", "val", "test"])
        config = TrainingConfig.from_yaml(data)
        sm_hp = config.to_sagemaker_hyperparameters()
        assert "data_channels" not in sm_hp

    def test_data_channels_empty_rejected(self):
        data = self._make_config(data_channels=[])
        with pytest.raises(ValidationError, match="data_channels"):
            TrainingConfig.from_yaml(data)

    def test_data_channels_missing_train_rejected(self):
        data = self._make_config(data_channels=["val", "test"])
        with pytest.raises(ValidationError, match="train"):
            TrainingConfig.from_yaml(data)

    def test_data_channels_invalid_name_rejected(self):
        data = self._make_config(data_channels=["train", "unknown"])
        with pytest.raises(ValidationError, match="Invalid channel"):
            TrainingConfig.from_yaml(data)

    def test_data_channels_train_only(self):
        data = self._make_config(data_channels=["train"])
        config = TrainingConfig.from_yaml(data)
        assert config.data_channels == ["train"]

    def test_to_wandb_config_structure(self):
        """to_wandb_config は hyperparameters と meta の2グループのみ返す"""
        data = self._make_config()
        config = TrainingConfig.from_yaml(data)
        wandb_config = config.to_wandb_config()

        assert set(wandb_config.keys()) == {"hyperparameters", "meta"}

    def test_to_wandb_config_hyperparameters(self):
        """hyperparameters グループは Hyperparameters.model_dump() と一致する"""
        data = self._make_config()
        config = TrainingConfig.from_yaml(data)
        wandb_config = config.to_wandb_config()

        expected_hp = config.hyperparameters.model_dump()
        assert wandb_config["hyperparameters"] == expected_hp

    def test_to_wandb_config_meta(self):
        """meta グループに architecture と dataset が含まれる"""
        data = self._make_config()
        config = TrainingConfig.from_yaml(data)
        wandb_config = config.to_wandb_config()

        assert wandb_config["meta"]["architecture"] == "efficientnetv2_b0"
        assert wandb_config["meta"]["dataset"] == "stanfordcars"

    def test_to_wandb_config_no_model_dir(self):
        """WandB config に model_dir 等の環境パスが含まれない"""
        data = self._make_config()
        config = TrainingConfig.from_yaml(data)
        wandb_config = config.to_wandb_config()

        all_keys = set()
        for v in wandb_config.values():
            if isinstance(v, dict):
                all_keys.update(v.keys())
        assert "model_dir" not in all_keys
